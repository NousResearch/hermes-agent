//! Per-tool approval policy: strictest-wins `approvals.tools` resolution with
//! targeted argument rules, a linear-time RFC 5322 recipient scanner,
//! canonical invocation digests, redacted display helpers, and a pure dry-run
//! decision preview.
//!
//! Policy keys are tool names or `fnmatch` globs, optionally narrowed to one
//! argument value: `send_message`, `mcp_gmail_*`,
//! `send_message(target=telegram:*)`. The strictest verb among every matching
//! rule decides (`deny` over `ask` over `allow`), so neither declaration
//! order nor a more specific spelling can loosen a rule. A rule key that is
//! neither a plain name/glob nor `tool(argument=glob)` makes the whole
//! policy unusable, and callers refuse the call (fail closed).
//!
//! Argument values are scanned in linear time, including list elements, nested
//! mapping keys and values, separated text, and bare RFC 5322 addresses. Deny
//! and ask rules match any extracted item; multi-item allow rules require every
//! item to match through one of its own text forms. Text that cannot be scanned
//! safely forces at least `ask`; it never produces an `allow` decision (fail
//! closed).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use hermes_core::SecretScope;
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::redact::Redactor;

pub use hermes_core::config::ToolVerb;

/// Maximum number of Unicode scalar values shown for invocation arguments.
const DISPLAY_ARGS_CHARS: usize = 600;
/// Maximum number of Unicode scalar values shown for a complete invocation.
const DISPLAY_INVOCATION_CHARS: usize = 700;
/// Maximum number of Unicode scalar values shown for a tool name.
const DISPLAY_TOOL_CHARS: usize = 160;
/// Maximum number of Unicode scalar values shown for one rule key.
const DISPLAY_RULE_CHARS: usize = 240;
/// Maximum JSON container nesting accepted by policy and display helpers.
const MAX_JSON_DEPTH: usize = 64;

/// Case-sensitive `fnmatch` matching for already-lowercased names and patterns.
///
/// Supports `*`, `?`, `[seq]`, and `[!seq]` character classes over Unicode
/// scalar values. Only a leading `!` negates a class; a leading `^` is a
/// literal character, matching Python's `fnmatch.fnmatchcase`. An unclosed `[`
/// is matched literally. The matcher is iterative with a single star
/// backtrack point, so it never recurses, never panics, and runs in
/// `O(name × pattern)` time in the worst case.
pub fn fnmatch_case(name: &str, pattern: &str) -> bool {
    let text: Vec<char> = name.chars().collect();
    let pattern: Vec<char> = pattern.chars().collect();
    let mut text_index = 0;
    let mut pattern_index = 0;
    let mut star_pattern: Option<usize> = None;
    let mut star_text = 0;

    while text_index < text.len() {
        let mut matched = false;
        if let Some(&pattern_char) = pattern.get(pattern_index) {
            match pattern_char {
                '*' => {
                    star_pattern = Some(pattern_index);
                    star_text = text_index;
                    pattern_index += 1;
                    continue;
                }
                '?' => {
                    matched = true;
                    pattern_index += 1;
                }
                '[' => {
                    if let Some((class_matched, next_index)) =
                        match_class(text[text_index], &pattern, pattern_index)
                    {
                        matched = class_matched;
                        pattern_index = next_index;
                    } else {
                        matched = pattern_char == text[text_index];
                        pattern_index += 1;
                    }
                }
                literal => {
                    matched = literal == text[text_index];
                    pattern_index += 1;
                }
            }
        }

        if matched {
            text_index += 1;
            continue;
        }

        if let Some(star_index) = star_pattern {
            star_text += 1;
            text_index = star_text;
            pattern_index = star_index + 1;
        } else {
            return false;
        }
    }

    while pattern
        .get(pattern_index)
        .is_some_and(|value| *value == '*')
    {
        pattern_index += 1;
    }
    pattern_index == pattern.len()
}

/// Match one character against the class starting at `start`, returning the
/// class verdict and the pattern index just past the closing `]`.
///
/// Returns `None` when the class has no closing bracket, so the caller can
/// treat the opening `[` literally.
fn match_class(ch: char, pattern: &[char], start: usize) -> Option<(bool, usize)> {
    let mut index = start.checked_add(1)?;
    let negated = pattern.get(index).is_some_and(|value| *value == '!');
    if negated {
        index += 1;
    }

    let class_start = index;
    if pattern.get(index) == Some(&']') {
        index += 1;
    }
    while pattern.get(index).is_some_and(|value| *value != ']') {
        index += 1;
    }
    if index >= pattern.len() {
        return None;
    }

    let class = pattern.get(class_start..index)?;
    let mut matched = false;
    let mut position = 0;
    while position < class.len() {
        let first = class[position];
        if position + 2 < class.len() && class[position + 1] == '-' {
            let last = class[position + 2];
            if first <= ch && ch <= last {
                matched = true;
            }
            position += 3;
        } else {
            if first == ch {
                matched = true;
            }
            position += 1;
        }
    }

    Some((if negated { !matched } else { matched }, index + 1))
}

/// Strictness rank of one verb (`deny` > `ask` > `allow`).
const fn verb_rank(verb: ToolVerb) -> u8 {
    match verb {
        ToolVerb::Allow => 0,
        ToolVerb::Ask => 1,
        ToolVerb::Deny => 2,
    }
}

/// The stricter of two optional verbs; `None` only when both are `None`.
const fn strictest_verb(
    current: Option<ToolVerb>,
    candidate: Option<ToolVerb>,
) -> Option<ToolVerb> {
    match (current, candidate) {
        (Some(a), Some(b)) if verb_rank(b) > verb_rank(a) => Some(b),
        (Some(a), _) => Some(a),
        (None, b) => b,
    }
}

/// Why the per-tool policy could not be evaluated; the caller must refuse the
/// call rather than guess (fail closed).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ToolPolicyFault {
    /// A rule key is neither a tool name/glob nor `tool(argument=glob)`.
    #[error("approvals.tools rule '{key}' is not 'tool' or 'tool(argument=glob)'")]
    MalformedRule {
        /// The rejected rule key.
        key: String,
    },
}

/// Whether one rule governed one call, including the case where that could not
/// be established safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleMatch {
    /// The rule does not govern the call.
    No,
    /// The rule governs the call.
    Yes,
    /// The rule's argument value could not be scanned safely. Deny and ask
    /// rules retain their strictness; an allow rule cannot match this verdict.
    Unverifiable,
}

/// One `approvals.tools` entry, parsed once where it enters evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolRule {
    /// The trimmed key as written in configuration.
    key: String,
    /// The lowercased tool name or `fnmatch` glob.
    tool: String,
    /// The configured verb.
    verb: ToolVerb,
    /// The targeted argument name, when the key narrows to one argument.
    arg: Option<String>,
    /// The lowercased value glob the targeted argument must match.
    value: Option<String>,
}

impl ToolRule {
    /// Parse one `approvals.tools` key.
    ///
    /// A key is a tool name or `fnmatch` glob, optionally narrowed to one
    /// argument value: `send_message`, `mcp_gmail_*`,
    /// `send_message(target=telegram:*)`. A targeted key must read
    /// `tool(argument=glob)` with an identifier argument name and its final
    /// character must close the value. Newlines and carriage returns are
    /// rejected anywhere in the key; any other malformed shape also fails
    /// closed. Full argument-aware matching is used both by policy previews
    /// and by inner dispatch through `ApprovalEngine::evaluate_tool`.
    pub fn parse(key: &str, verb: ToolVerb) -> Result<Self, ToolPolicyFault> {
        let malformed = || ToolPolicyFault::MalformedRule {
            key: key.to_owned(),
        };
        if key.contains(['\n', '\r']) {
            return Err(malformed());
        }
        let text = key.trim();
        if text.is_empty() {
            return Err(malformed());
        }
        if !text.contains('(') && !text.contains(')') {
            return Ok(Self {
                key: text.to_owned(),
                tool: text.to_lowercase(),
                verb,
                arg: None,
                value: None,
            });
        }

        let Some(open) = text.find('(') else {
            return Err(malformed());
        };
        let tool = text[..open].trim();
        if tool.is_empty() || tool.contains(')') || tool.contains('=') || !text.ends_with(')') {
            return Err(malformed());
        }
        let body = &text[open + 1..text.len() - 1];
        let Some(first) = body.chars().next() else {
            return Err(malformed());
        };
        if !first.is_ascii_alphabetic() && first != '_' {
            return Err(malformed());
        }
        let name_end = body
            .find(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
            .unwrap_or(body.len());
        if !body[name_end..].starts_with('=') {
            return Err(malformed());
        }
        Ok(Self {
            key: text.to_owned(),
            tool: tool.to_lowercase(),
            verb,
            arg: Some(body[..name_end].to_owned()),
            value: Some(body[name_end + 1..].trim().to_lowercase()),
        })
    }

    /// The trimmed rule key as written in configuration.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The lowercased tool name or `fnmatch` glob this rule matches.
    #[must_use]
    pub fn tool(&self) -> &str {
        &self.tool
    }

    /// The configured verb.
    #[must_use]
    pub fn verb(&self) -> ToolVerb {
        self.verb
    }

    /// The targeted argument name, when this rule narrows to one argument.
    #[must_use]
    pub fn arg(&self) -> Option<&str> {
        self.arg.as_deref()
    }

    /// The lowercased value glob the targeted argument must match.
    #[must_use]
    pub fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    /// Whether this rule governs one call.
    ///
    /// The tool pattern matches the name case-insensitively. A plain rule then
    /// matches. Targeted deny and ask rules match any text carried by any ASCII
    /// case-variant of their argument; targeted allow rules additionally require
    /// every item in a multi-item value to match (a missing argument reads as
    /// empty). Missing and unrecognized `send_message` actions normalize to
    /// `send`. Deny and ask keep their first case-variant match; allow inspects
    /// every variant and treats conflicting
    /// matches as unverifiable. Within one targeted value, allow and ask scan
    /// every candidate so malformed text cannot be hidden.
    #[must_use]
    pub fn matches(&self, tool_name: &str, args: &Value) -> RuleMatch {
        let name = tool_name.trim().to_lowercase();
        if !fnmatch_case(&name, &self.tool) {
            return RuleMatch::No;
        }
        let (Some(arg), Some(value)) = (&self.arg, &self.value) else {
            return RuleMatch::Yes;
        };
        if name == "send_message" && arg.eq_ignore_ascii_case("action") {
            let mut found = false;
            let mut matched = false;
            let mut conflicting = false;
            for (key, raw) in args.as_object().into_iter().flatten() {
                if !key.eq_ignore_ascii_case(arg) {
                    continue;
                }
                found = true;
                let action = match raw {
                    Value::String(action)
                        if matches!(action.as_str(), "list" | "react" | "unreact") =>
                    {
                        action.as_str()
                    }
                    _ => "send",
                };
                if fnmatch_case(action, value) {
                    if self.verb != ToolVerb::Allow {
                        return RuleMatch::Yes;
                    }
                    matched = true;
                } else {
                    conflicting = true;
                }
            }
            return if matched && conflicting {
                RuleMatch::Unverifiable
            } else if matched || (!found && fnmatch_case("send", value)) {
                RuleMatch::Yes
            } else {
                RuleMatch::No
            };
        }
        let Some(object) = args.as_object() else {
            return self.matches_argument_value(arg, value, &Value::Null);
        };
        let mut found = false;
        let mut matched = false;
        let mut conflicting = false;
        let mut unverifiable = false;
        for (key, raw) in object {
            if !key.eq_ignore_ascii_case(arg) {
                continue;
            }
            found = true;
            match self.matches_argument_value(arg, value, raw) {
                RuleMatch::Yes if self.verb == ToolVerb::Allow => matched = true,
                RuleMatch::Yes => return RuleMatch::Yes,
                RuleMatch::Unverifiable => unverifiable = true,
                RuleMatch::No => conflicting = true,
            }
        }
        if unverifiable || (matched && conflicting) {
            RuleMatch::Unverifiable
        } else if matched {
            RuleMatch::Yes
        } else if found {
            RuleMatch::No
        } else {
            self.matches_argument_value(arg, value, &Value::Null)
        }
    }

    /// Multi-item targeted allows require every item to match through at least
    /// one of its own text forms; an unverifiable item fails closed.
    fn matches_argument_value(&self, arg: &str, value: &str, raw: &Value) -> RuleMatch {
        let path_glob = (is_path_argument(arg) || value.contains('/')).then(|| {
            let normalized = normalize_path_lexically(value);
            (normalized.normalized, normalized.absolute)
        });
        if self.verb == ToolVerb::Allow {
            let Some(items) = allow_argument_items(raw, path_glob.is_some()) else {
                return RuleMatch::Unverifiable;
            };
            return match_allow_items(&items, value, path_glob.as_ref());
        }
        let mut matcher = ArgumentMatcher {
            glob: value,
            path_glob,
            verb: self.verb,
            stop_on_match: self.verb == ToolVerb::Deny,
            matched: false,
            unverifiable: false,
        };
        if match_argument(raw, &mut matcher).is_none() || matcher.unverifiable {
            RuleMatch::Unverifiable
        } else if matcher.matched {
            RuleMatch::Yes
        } else {
            RuleMatch::No
        }
    }
}

/// The per-tool policy decision for one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPolicyDecision {
    /// The strictest verb among the matching rules (`None` when no rule
    /// matched, leaving the standard approval rules to decide).
    pub verb: Option<ToolVerb>,
    /// Keys of the rules carrying the decided verb, in declaration order.
    pub deciding_rules: Vec<String>,
    /// Every matched rule key with its verb, in declaration order.
    pub matched_rules: Vec<(String, ToolVerb)>,
    /// At least one targeted rule had an argument value that could not be
    /// scanned safely, forcing at least `ask` regardless of its configured verb.
    pub fail_closed: bool,
}

/// Evaluate the per-tool policy for one call, arguments included.
///
/// Every verifiable rule that matches the call contributes its verb and the
/// strictest wins (`deny` > `ask` > `allow`). An unverifiable argument makes
/// a `deny` or `ask` rule match, while an unverifiable `allow` never matches
/// and instead forces the overall decision to at least `ask`. A malformed
/// rule key makes the whole policy unusable and is returned as an error, so
/// the caller refuses the call.
pub fn evaluate_tool_policy(
    policy: &[(String, ToolVerb)],
    tool_name: &str,
    args: &Value,
) -> Result<ToolPolicyDecision, ToolPolicyFault> {
    let name = tool_name.trim().to_lowercase();
    let mut decision = ToolPolicyDecision {
        verb: None,
        deciding_rules: Vec::new(),
        matched_rules: Vec::new(),
        fail_closed: false,
    };
    for (key, verb) in policy {
        let rule = ToolRule::parse(key, *verb)?;
        match rule.matches(&name, args) {
            RuleMatch::No => {}
            RuleMatch::Yes => {
                decision.matched_rules.push((rule.key().to_owned(), *verb));
                decision.verb = strictest_verb(decision.verb, Some(*verb));
            }
            RuleMatch::Unverifiable => {
                decision.fail_closed = true;
                if *verb != ToolVerb::Allow {
                    decision.matched_rules.push((rule.key().to_owned(), *verb));
                    decision.verb = strictest_verb(decision.verb, Some(*verb));
                }
            }
        }
    }
    if decision.fail_closed && decision.verb != Some(ToolVerb::Deny) {
        decision.verb = strictest_verb(decision.verb, Some(ToolVerb::Ask));
    }
    let deciding_rules = decision
        .matched_rules
        .iter()
        .filter(|(_, matched)| Some(*matched) == decision.verb)
        .map(|(key, _)| key.clone())
        .collect();
    decision.deciding_rules = deciding_rules;
    Ok(decision)
}

/// Resolve the strictest configured verb for `tool_name` from name-only
/// rules.
///
/// Every rule whose tool pattern matches the name contributes its verb and
/// the strictest wins (`deny` > `ask` > `allow`), so neither declaration
/// order nor a more specific spelling can loosen a rule. Targeted rules
/// narrow a rule to one argument value and never match on a name alone; use
/// [`evaluate_tool_policy`] for the full decision with arguments. A key that
/// is not a valid rule shape fails closed as `deny`.
pub fn resolve_tool_policy(policy: &[(String, ToolVerb)], tool_name: &str) -> Option<ToolVerb> {
    let name = tool_name.trim().to_lowercase();
    let mut verb = None;
    for (key, entry_verb) in policy {
        match ToolRule::parse(key, *entry_verb) {
            Ok(rule) => {
                if rule.arg.is_none() && fnmatch_case(&name, &rule.tool) {
                    verb = strictest_verb(verb, Some(*entry_verb));
                }
            }
            Err(_) => return Some(ToolVerb::Deny),
        }
    }
    verb
}

/// Whether a character is formatting or control text that must not split a
/// policy candidate or survive into a human-facing preview.
fn is_ignored_format_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{061C}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{2029}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{3164}'
                | '\u{FE00}'..='\u{FE0F}'
                | '\u{FEFF}'
                | '\u{FFA0}'
                | '\u{FFF9}'..='\u{FFFB}'
                | '\u{E0001}'
                | '\u{E0020}'..='\u{E007F}'
        )
}

/// Whether `ch` ends an address token outside quotes and domain literals.
fn is_address_delimiter(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '<' | '>' | ',' | ';' | ':' | '(' | ')')
}

/// Decode RFC 5322 quoted strings and quoted pairs, optionally removing
/// domain-literal brackets. The raw candidate is also matched separately.
fn decode_address_token(token: &str, strip_domain_brackets: bool) -> String {
    let mut decoded = String::with_capacity(token.len());
    let mut quoted = false;
    let mut escaped = false;
    let mut domain_depth = 0_usize;
    let mut seen_at = false;
    for ch in token.chars() {
        if is_ignored_format_char(ch) {
            continue;
        }
        if escaped {
            decoded.push(ch);
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '"' if domain_depth == 0 => quoted = !quoted,
            '[' if !quoted && seen_at && strip_domain_brackets => {
                domain_depth = domain_depth.saturating_add(1);
            }
            ']' if !quoted && domain_depth > 0 && strip_domain_brackets => {
                domain_depth -= 1;
            }
            _ => {
                seen_at |= ch == '@';
                decoded.push(ch);
            }
        }
    }
    if escaped {
        decoded.push('\\');
    }
    decoded
}

/// Lazy source of raw and normalized address candidates.
struct AddressTokens<'a> {
    chars: std::str::Chars<'a>,
    skip: &'a str,
    current: String,
    quoted: bool,
    escaped: bool,
    domain_depth: usize,
    pending: std::collections::VecDeque<String>,
    finished: bool,
}

impl AddressTokens<'_> {
    fn finish_token(&mut self) -> Option<String> {
        let raw = std::mem::take(&mut self.current);
        let local_decoded = decode_address_token(&raw, false);
        let fully_decoded = decode_address_token(&raw, true);
        if raw.contains('@') && raw != self.skip {
            self.pending.push_back(raw);
        }
        for candidate in [local_decoded, fully_decoded] {
            if candidate.contains('@')
                && candidate != self.skip
                && !self.pending.contains(&candidate)
            {
                self.pending.push_back(candidate);
            }
        }
        self.pending.pop_front()
    }

    fn next_group(&mut self) -> Option<Vec<String>> {
        let first = self.next()?;
        let mut group = vec![first];
        group.extend(self.pending.drain(..));
        Some(group)
    }
}

impl Iterator for AddressTokens<'_> {
    type Item = String;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(pending) = self.pending.pop_front() {
            return Some(pending);
        }
        if self.finished {
            return None;
        }
        loop {
            let Some(ch) = self.chars.next() else {
                self.finished = true;
                return self.finish_token();
            };
            if !self.escaped && !self.quoted && self.domain_depth == 0 && is_address_delimiter(ch) {
                if let Some(token) = self.finish_token() {
                    return Some(token);
                }
                continue;
            }
            self.current.push(ch);
            if self.escaped {
                self.escaped = false;
                continue;
            }
            match ch {
                '\\' => self.escaped = true,
                '"' if self.domain_depth == 0 => self.quoted = !self.quoted,
                '[' if !self.quoted => {
                    self.domain_depth = self.domain_depth.saturating_add(1);
                }
                ']' if !self.quoted && self.domain_depth > 0 => self.domain_depth -= 1,
                _ => {}
            }
        }
    }
}

/// Address candidates in order, without materializing the complete list.
fn address_tokens<'a>(source: &'a str, skip: &'a str) -> AddressTokens<'a> {
    AddressTokens {
        chars: source.chars(),
        skip,
        current: String::new(),
        quoted: false,
        escaped: false,
        domain_depth: 0,
        pending: std::collections::VecDeque::new(),
        finished: false,
    }
}

/// `text` with RFC 5322 comments dropped and folding whitespace around `@`
/// and `.` removed, in one linear pass.
///
/// Comments may nest and are replaced by a single space; quoted strings pass
/// through untouched, so a quoted separator or comma never splits an
/// address, and quoted-pair escapes are honoured inside and outside quotes.
/// Unclosed quotes, comments, domain literals, dangling escapes, and stray
/// closing brackets make the text unverifiable.
fn without_comments_and_folding(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    let mut domain_depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for ch in text.chars() {
        if escaped || ch == '\\' {
            escaped = !escaped;
            if depth == 0 {
                out.push(ch);
            }
            continue;
        }
        if quoted {
            out.push(ch);
            quoted = ch != '"';
            continue;
        }
        match ch {
            '"' if depth == 0 && domain_depth == 0 => {
                quoted = true;
                out.push('"');
            }
            '(' if domain_depth == 0 => {
                depth += 1;
                if depth == 1 {
                    out.push(' ');
                }
            }
            ')' if depth > 0 => depth -= 1,
            ')' if domain_depth == 0 => return None,
            '[' if depth == 0 => {
                domain_depth = domain_depth.saturating_add(1);
                out.push(ch);
            }
            ']' if depth == 0 && domain_depth > 0 => {
                domain_depth -= 1;
                out.push(ch);
            }
            ']' if depth == 0 => return None,
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    if depth != 0 || domain_depth != 0 || quoted || escaped {
        return None;
    }
    Some(strip_folding_whitespace(&out))
}

/// Collapse whitespace and invisible formatting, then drop spaces adjacent to
/// `@` and `.` so folded addresses still read as one recipient.
fn strip_folding_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    let mut previous_was_address_punct = false;
    for ch in text.chars() {
        if is_ignored_format_char(ch) {
            continue;
        }
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        if ch == '@' || ch == '.' {
            pending_space = false;
            out.push(ch);
            previous_was_address_punct = true;
        } else {
            if pending_space && !previous_was_address_punct {
                out.push(' ');
            }
            pending_space = false;
            out.push(ch);
            previous_was_address_punct = false;
        }
    }
    out
}

struct LexicalPath {
    normalized: String,
    has_parent: bool,
    escapes_root: bool,
    absolute: bool,
}

fn normalize_path_lexically(text: &str) -> LexicalPath {
    let bytes = text.as_bytes();
    let has_drive_prefix = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let slashified = text.replace('\\', "/");
    let drive_relative = has_drive_prefix && slashified.as_bytes().get(2) != Some(&b'/');
    let absolute = slashified.starts_with('/') || has_drive_prefix;
    let mut segments = Vec::new();
    let mut has_parent = drive_relative;
    let mut escapes_root = drive_relative;
    for segment in slashified.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                has_parent = true;
                if segments.last().is_some_and(|previous| *previous != "..") {
                    let _ = segments.pop();
                } else if absolute {
                    escapes_root = true;
                } else {
                    segments.push("..");
                    escapes_root = true;
                }
            }
            _ => segments.push(segment),
        }
    }
    let body = segments.join("/");
    let normalized = if absolute {
        if body.is_empty() {
            "/".to_owned()
        } else {
            format!("/{body}")
        }
    } else {
        body
    };
    LexicalPath {
        normalized,
        has_parent,
        escapes_root,
        absolute,
    }
}

fn is_path_argument(arg: &str) -> bool {
    [
        "path",
        "file_path",
        "filepath",
        "filename",
        "file_name",
        "file",
        "target_path",
        "source",
        "destination",
        "dest",
        "dir",
        "directory",
        "cwd",
        "workdir",
    ]
    .iter()
    .any(|name| arg.eq_ignore_ascii_case(name))
}

/// Lazy, allocation-per-candidate rule matching. `allow` and `ask` scan all
/// branches so a later malformed value still makes them unverifiable.
struct ArgumentMatcher<'a> {
    glob: &'a str,
    path_glob: Option<(String, bool)>,
    verb: ToolVerb,
    stop_on_match: bool,
    matched: bool,
    unverifiable: bool,
}

impl ArgumentMatcher<'_> {
    fn check(&mut self, candidate: &str) -> bool {
        let normalized = candidate
            .chars()
            .filter(|ch| !is_ignored_format_char(*ch))
            .collect::<String>()
            .to_lowercase();
        let path = self
            .path_glob
            .as_ref()
            .map(|_| normalize_path_lexically(&normalized));
        let mut normalized_path_match = false;
        if let (Some((glob, glob_absolute)), Some(path)) = (self.path_glob.as_ref(), path.as_ref())
        {
            if self.verb == ToolVerb::Allow && path.has_parent {
                self.unverifiable = true;
            } else {
                normalized_path_match = fnmatch_case(&path.normalized, glob);
                if path.escapes_root || (path.absolute && !glob_absolute) {
                    self.unverifiable = true;
                }
            }
        }
        if fnmatch_case(&normalized, self.glob) || normalized_path_match {
            self.matched = true;
            return self.stop_on_match;
        }
        false
    }
}

/// Match every relevant representation of one string without first building
/// a vector of candidates.
fn match_string_text(text: &str, matcher: &mut ArgumentMatcher) -> Option<()> {
    let stripped = text.trim();
    let unfolded = if text.contains('@') {
        Some(without_comments_and_folding(text)?)
    } else {
        None
    };
    if matcher.check(text) || (stripped != text && matcher.check(stripped)) {
        return Some(());
    }
    if let Some(unfolded) = unfolded {
        for source in [text, unfolded.as_str()] {
            for token in address_tokens(source, stripped) {
                if matcher.check(&token) {
                    return Some(());
                }
            }
        }
    }
    if text.contains(',') || text.contains(';') {
        for item in text.split([',', ';']) {
            let item = item.trim();
            if !item.is_empty() && item != stripped && matcher.check(item) {
                return Some(());
            }
        }
    }
    Some(())
}

/// Match nested object keys and values, scalar serializations, and null as empty text.
fn nested_texts(value: &Value, depth: usize, matcher: &mut ArgumentMatcher) -> Option<()> {
    if depth > MAX_JSON_DEPTH {
        return None;
    }
    match value {
        Value::String(text) => match_string_text(text, matcher),
        Value::Array(items) => {
            for item in items {
                nested_texts(item, depth + 1, matcher)?;
                if matcher.matched && matcher.stop_on_match {
                    return Some(());
                }
            }
            Some(())
        }
        Value::Object(map) => {
            for key in map.keys() {
                match_string_text(key, matcher)?;
                if matcher.matched && matcher.stop_on_match {
                    return Some(());
                }
            }
            for item in map.values() {
                nested_texts(item, depth + 1, matcher)?;
                if matcher.matched && matcher.stop_on_match {
                    return Some(());
                }
            }
            Some(())
        }
        Value::Null => {
            let _ = matcher.check("");
            Some(())
        }
        other => {
            let _ = matcher.check(&serde_json::to_string(other).unwrap_or_default());
            Some(())
        }
    }
}

/// Match a top-level argument against its canonical serialization and every
/// nested value. Excessive nesting is unverifiable rather than recursive
/// without limit.
fn match_argument(value: &Value, matcher: &mut ArgumentMatcher) -> Option<()> {
    match value {
        Value::Null => {
            let _ = matcher.check("");
            Some(())
        }
        Value::String(text) => match_string_text(text, matcher),
        other => {
            let canonical = canonical_json(other)?;
            if matcher.check(&serde_json::to_string(&canonical).unwrap_or_default()) {
                return Some(());
            }
            nested_texts(other, 0, matcher)
        }
    }
}

enum AllowArgumentItem<'a> {
    Value(&'a Value),
    Text(String),
    Address(Vec<String>),
}

fn separated_allow_items(text: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut start = 0;
    let mut quoted = false;
    let mut escaped = false;
    let mut comment_depth = 0_usize;
    let mut domain_depth = 0_usize;
    for (index, ch) in text.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '(' if !quoted && domain_depth == 0 => {
                comment_depth = comment_depth.saturating_add(1);
            }
            ')' if !quoted && comment_depth > 0 => comment_depth -= 1,
            '"' if comment_depth == 0 && domain_depth == 0 => quoted = !quoted,
            '[' if !quoted && comment_depth == 0 => {
                domain_depth = domain_depth.saturating_add(1);
            }
            ']' if !quoted && comment_depth == 0 && domain_depth > 0 => domain_depth -= 1,
            ',' | ';' | '\n' | '\r' | '\t' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}'
            | '\u{2029}'
                if !quoted && comment_depth == 0 && domain_depth == 0 =>
            {
                let item = text[start..index].trim();
                if !item.is_empty() {
                    items.push(item);
                }
                start = index + ch.len_utf8();
            }
            _ => {}
        }
    }
    let item = text[start..].trim();
    if !item.is_empty() {
        items.push(item);
    }
    items
}

fn has_multiple_at_signs(text: &str) -> bool {
    text.chars()
        .filter(|ch| !is_ignored_format_char(*ch))
        .filter(|ch| *ch == '@')
        .take(2)
        .count()
        > 1
}

fn collect_allow_string_items(
    text: &str,
    items: &mut Vec<AllowArgumentItem<'_>>,
    path_glob: bool,
) -> Option<()> {
    if path_glob {
        items.push(AllowArgumentItem::Text(text.to_owned()));
        return Some(());
    }
    let multiple_addresses = has_multiple_at_signs(text);
    let separated = separated_allow_items(text);
    if separated.len() > 1 {
        for item in separated {
            collect_allow_string_items(item, items, path_glob)?;
        }
        return Some(());
    }
    let unfolded = if text.contains('@') {
        Some(without_comments_and_folding(text)?)
    } else {
        None
    };
    let source = unfolded.as_deref().unwrap_or(text);
    let multiple_addresses = multiple_addresses || has_multiple_at_signs(source);
    let separated = separated_allow_items(source);
    if separated.len() > 1 {
        for item in separated {
            collect_allow_string_items(item, items, path_glob)?;
        }
        return Some(());
    }
    let mut addresses = address_tokens(source, source.trim());
    let mut groups = Vec::new();
    while let Some(group) = addresses.next_group() {
        groups.push(group);
    }
    if multiple_addresses
        && (groups.is_empty()
            || groups
                .iter()
                .flatten()
                .any(|candidate| has_multiple_at_signs(candidate)))
    {
        return None;
    }
    if groups.len() > 1 || multiple_addresses {
        items.extend(groups.into_iter().map(AllowArgumentItem::Address));
    } else {
        items.push(AllowArgumentItem::Text(text.to_owned()));
    }
    Some(())
}

fn collect_allow_argument_items<'a>(
    value: &'a Value,
    depth: usize,
    items: &mut Vec<AllowArgumentItem<'a>>,
    path_glob: bool,
) -> Option<()> {
    if depth > MAX_JSON_DEPTH {
        return None;
    }
    match value {
        Value::String(text) => collect_allow_string_items(text, items, path_glob),
        Value::Array(values) => {
            for value in values {
                collect_allow_argument_items(value, depth + 1, items, path_glob)?;
            }
            Some(())
        }
        Value::Object(map) => {
            for key in map.keys() {
                collect_allow_string_items(key, items, path_glob)?;
            }
            for value in map.values() {
                collect_allow_argument_items(value, depth + 1, items, path_glob)?;
            }
            Some(())
        }
        other => {
            items.push(AllowArgumentItem::Value(other));
            Some(())
        }
    }
}

fn allow_argument_items(value: &Value, path_glob: bool) -> Option<Vec<AllowArgumentItem<'_>>> {
    let mut items = Vec::new();
    collect_allow_argument_items(value, 0, &mut items, path_glob)?;
    Some(items)
}

fn match_allow_text(text: &str, matcher: &mut ArgumentMatcher, path_glob: bool) -> Option<()> {
    if path_glob {
        let _ = matcher.check(text);
        return Some(());
    }
    if has_multiple_at_signs(text) {
        return None;
    }
    let stripped = text.trim();
    let unfolded = if text.contains('@') {
        let unfolded = without_comments_and_folding(text)?;
        if has_multiple_at_signs(&unfolded) {
            return None;
        }
        Some(unfolded)
    } else {
        None
    };
    let _ = matcher.check(text);
    if stripped != text {
        let _ = matcher.check(stripped);
    }
    if let Some(unfolded) = unfolded {
        for source in [text, unfolded.as_str()] {
            for token in address_tokens(source, stripped) {
                if has_multiple_at_signs(&token) {
                    return None;
                }
                let _ = matcher.check(&token);
            }
        }
    }
    Some(())
}

fn match_allow_items(
    items: &[AllowArgumentItem<'_>],
    glob: &str,
    path_glob: Option<&(String, bool)>,
) -> RuleMatch {
    if items.is_empty() {
        return RuleMatch::No;
    }
    let mut unmatched = false;
    for item in items {
        let mut matcher = ArgumentMatcher {
            glob,
            path_glob: path_glob.cloned(),
            verb: ToolVerb::Allow,
            stop_on_match: false,
            matched: false,
            unverifiable: false,
        };
        let scanned = match item {
            AllowArgumentItem::Value(value) => match_argument(value, &mut matcher),
            AllowArgumentItem::Text(text) => {
                match_allow_text(text, &mut matcher, path_glob.is_some())
            }
            AllowArgumentItem::Address(candidates) => {
                if candidates
                    .iter()
                    .any(|candidate| has_multiple_at_signs(candidate))
                {
                    return RuleMatch::Unverifiable;
                }
                for candidate in candidates {
                    let _ = matcher.check(candidate);
                }
                Some(())
            }
        };
        if scanned.is_none() || matcher.unverifiable {
            return RuleMatch::Unverifiable;
        }
        if !matcher.matched {
            unmatched = true;
        }
    }
    if unmatched {
        RuleMatch::No
    } else {
        RuleMatch::Yes
    }
}

/// Pure dry-run preview of the per-tool policy decision for one call.
///
/// This is the core decision helper behind a `hermes approvals test`
/// equivalent: it never prompts, persists, executes, or otherwise side-effects
/// anything. An unusable policy previews as a denial with a neutral reason,
/// exactly as the runtime would block; the invocation summary is redacted and
/// truncated as an approval prompt would show it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPolicyPreview {
    /// Sanitized, redacted, bounded tool name.
    pub tool: String,
    /// Redacted, bounded invocation summary as an approval prompt would show it.
    pub invocation: String,
    /// The decided verb (`None` when no rule matched, leaving the standard
    /// approval rules to decide).
    pub verb: Option<ToolVerb>,
    /// Keys of the rules carrying the decided verb, in declaration order.
    pub deciding_rules: Vec<String>,
    /// Every matched rule key with its verb, in declaration order.
    pub matched_rules: Vec<(String, ToolVerb)>,
    /// Neutral summary of the outcome; never echoes argument text.
    pub detail: String,
}

/// Preview the per-tool policy decision for one call without side effects.
///
/// See [`ToolPolicyPreview`]. Every caller-supplied display field is redacted,
/// stripped of control characters, re-redacted, and independently bounded.
pub fn preview_tool_call(
    policy: &[(String, ToolVerb)],
    tool_name: &str,
    args: &Value,
    secrets: Option<&SecretScope>,
) -> ToolPolicyPreview {
    let invocation = display_invocation(tool_name, args, secrets);
    let safe_tool = sanitize_display_text(tool_name, secrets, DISPLAY_TOOL_CHARS);
    match evaluate_tool_policy(policy, tool_name, args) {
        Ok(decision) => ToolPolicyPreview {
            tool: safe_tool,
            invocation,
            verb: decision.verb,
            deciding_rules: decision
                .deciding_rules
                .iter()
                .map(|key| sanitize_display_text(key, secrets, DISPLAY_RULE_CHARS))
                .collect(),
            matched_rules: decision
                .matched_rules
                .iter()
                .map(|(key, verb)| {
                    (
                        sanitize_display_text(key, secrets, DISPLAY_RULE_CHARS),
                        *verb,
                    )
                })
                .collect(),
            detail: preview_detail(decision.verb, decision.fail_closed),
        },
        Err(_) => ToolPolicyPreview {
            tool: safe_tool,
            invocation,
            verb: Some(ToolVerb::Deny),
            deciding_rules: Vec::new(),
            matched_rules: Vec::new(),
            detail: "blocked: the per-tool approval policy (approvals.tools in config.yaml) \
                     could not be evaluated"
                .to_owned(),
        },
    }
}

/// Neutral outcome summary, with the fail-closed note when one applied.
fn preview_detail(verb: Option<ToolVerb>, fail_closed: bool) -> String {
    let base = match verb {
        None => "no matching rule; the standard approval rules decide",
        Some(ToolVerb::Allow) => {
            "runs without an approvals.tools prompt (other guards still apply)"
        }
        Some(ToolVerb::Ask) => {
            "asks a person every time; a session or always answer covers only these exact arguments"
        }
        Some(ToolVerb::Deny) => "blocked, even in yolo mode",
    };
    if fail_closed {
        format!("{base}; an argument value could not be scanned, so the decision was escalated")
    } else {
        base.to_owned()
    }
}

/// Redact before and after removing ignored formatting and control characters.
fn sanitize_unbounded_text(raw: &str, secrets: Option<&SecretScope>) -> String {
    let redacted = Redactor::redact_text(raw, secrets);
    let stripped = redacted
        .chars()
        .filter(|ch| !is_ignored_format_char(*ch))
        .collect::<String>();
    Redactor::redact_text(&stripped, secrets)
}

/// Bound sanitized text by Unicode scalar values, retaining a character count.
fn bounded_display_text(text: &str, max_chars: usize) -> String {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text.to_owned();
    }
    let suffix = format!("… ({total_chars} chars)");
    let keep = max_chars.saturating_sub(suffix.chars().count());
    let mut bounded = text.chars().take(keep).collect::<String>();
    let _ = write!(bounded, "{suffix}");
    bounded
}

fn sanitize_display_text(raw: &str, secrets: Option<&SecretScope>, max_chars: usize) -> String {
    bounded_display_text(&sanitize_unbounded_text(raw, secrets), max_chars)
}

/// Canonicalize JSON object keys recursively with an explicit nesting bound.
fn canonical_json(value: &Value) -> Option<Value> {
    canonical_json_at(value, 0)
}

fn canonical_json_at(value: &Value, depth: usize) -> Option<Value> {
    if depth > MAX_JSON_DEPTH {
        return None;
    }
    match value {
        Value::Object(map) => {
            let sorted = map
                .iter()
                .map(|(key, value)| {
                    canonical_json_at(value, depth + 1).map(|canonical| (key.as_str(), canonical))
                })
                .collect::<Option<BTreeMap<_, _>>>()?;
            let mut object = serde_json::Map::new();
            for (key, value) in sorted {
                object.insert(key.to_owned(), value);
            }
            Some(Value::Object(object))
        }
        Value::Array(values) => Some(Value::Array(
            values
                .iter()
                .map(|value| canonical_json_at(value, depth + 1))
                .collect::<Option<Vec<_>>>()?,
        )),
        other => Some(other.clone()),
    }
}

/// Redact and sanitize every string leaf and object key with a nesting bound.
///
/// Object keys are re-emitted in sorted order, matching the canonical display
/// shape. Redacted keys that collide overwrite each other, which is acceptable
/// because this value is only used for display, never for policy decisions or
/// digests.
fn redact_json_value(value: Value, secrets: Option<&SecretScope>) -> Option<Value> {
    redact_json_value_at(value, secrets, 0)
}

fn redact_json_value_at(
    value: Value,
    secrets: Option<&SecretScope>,
    depth: usize,
) -> Option<Value> {
    if depth > MAX_JSON_DEPTH {
        return None;
    }
    match value {
        Value::String(text) => Some(Value::String(sanitize_unbounded_text(&text, secrets))),
        Value::Array(values) => Some(Value::Array(
            values
                .into_iter()
                .map(|value| redact_json_value_at(value, secrets, depth + 1))
                .collect::<Option<Vec<_>>>()?,
        )),
        Value::Object(object) => {
            let mut redacted = BTreeMap::new();
            for (key, value) in object {
                redacted.insert(
                    sanitize_unbounded_text(&key, secrets),
                    redact_json_value_at(value, secrets, depth + 1)?,
                );
            }
            Some(Value::Object(redacted.into_iter().collect()))
        }
        other => Some(other),
    }
}

/// Digest of one exact tool invocation.
///
/// The tool name is trimmed and lowercased, object keys are canonicalized
/// recursively up to the nesting bound, the envelope is serialized
/// deterministically, and the first 16 lowercase hexadecimal characters of the
/// SHA-256 digest are returned. Excessive nesting switches to an iterative,
/// length-framed hash so distinct invocations never share a fallback marker.
pub fn invocation_digest(tool_name: &str, args: &Value) -> String {
    let normalized = tool_name.trim().to_lowercase();
    let Some(canonical) = canonical_json(args) else {
        return deep_invocation_digest(&normalized, args);
    };
    let mut envelope = serde_json::Map::new();
    envelope.insert("args".to_owned(), canonical);
    envelope.insert("tool".to_owned(), Value::String(normalized));
    let serialized = serde_json::to_string(&Value::Object(envelope)).unwrap_or_default();
    let digest = hex::encode(Sha256::digest(serialized.as_bytes()));
    digest.chars().take(16).collect()
}

/// Hash an over-depth value without recursion, preserving array order and
/// sorting object keys just like the bounded canonical representation.
fn deep_invocation_digest(tool_name: &str, args: &Value) -> String {
    fn frame(hasher: &mut Sha256, tag: u8, len: usize) {
        hasher.update([tag]);
        hasher.update(u64::try_from(len).unwrap_or(u64::MAX).to_le_bytes());
    }

    let mut hasher = Sha256::new();
    hasher.update(b"deep-invocation\0");
    frame(&mut hasher, 0, tool_name.len());
    hasher.update(tool_name.as_bytes());
    let mut stack = vec![args];
    while let Some(value) = stack.pop() {
        match value {
            Value::Null => hasher.update([1]),
            Value::Bool(value) => hasher.update([2, u8::from(*value)]),
            Value::Number(number) => {
                let text = number.to_string();
                frame(&mut hasher, 3, text.len());
                hasher.update(text.as_bytes());
            }
            Value::String(text) => {
                frame(&mut hasher, 4, text.len());
                hasher.update(text.as_bytes());
            }
            Value::Array(items) => {
                frame(&mut hasher, 5, items.len());
                stack.extend(items.iter().rev());
            }
            Value::Object(map) => {
                frame(&mut hasher, 6, map.len());
                let mut entries = map.iter().collect::<Vec<_>>();
                entries.sort_unstable_by_key(|(left, _)| *left);
                for (key, _) in &entries {
                    frame(&mut hasher, 7, key.len());
                    hasher.update(key.as_bytes());
                }
                stack.extend(entries.into_iter().rev().map(|(_, value)| value));
            }
        }
    }
    let digest = hex::encode(hasher.finalize());
    digest.chars().take(16).collect()
}

/// Redacted, sanitized, bounded preview of an exact invocation.
///
/// Structured string leaves and object keys are redacted before serialization,
/// then the serialized JSON text is redacted again so credential shapes that
/// span multiple structured values are caught. Arguments and the complete
/// invocation, tool name included, have independent character bounds. Depth
/// beyond the JSON limit displays as `null` instead of recursing further.
pub fn display_invocation(tool_name: &str, args: &Value, secrets: Option<&SecretScope>) -> String {
    let serialized = canonical_json(args)
        .and_then(|canonical| redact_json_value(canonical, secrets))
        .and_then(|redacted| serde_json::to_string(&redacted).ok())
        .unwrap_or_else(|| "null".to_owned());
    let shown = sanitize_display_text(&serialized, secrets, DISPLAY_ARGS_CHARS);
    let invocation = format!("{tool_name} {shown}");
    sanitize_display_text(&invocation, secrets, DISPLAY_INVOCATION_CHARS)
}

/// Generic model-facing message for an unevaluable per-tool policy.
///
/// The concrete configuration value or error text is intentionally omitted.
pub fn unavailable_message(tool_name: &str) -> String {
    format!(
        "BLOCKED: '{tool_name}' was not run because the per-tool approval policy (approvals.tools in config.yaml) could not be evaluated; call blocked. Do NOT retry; ask the user to check the policy."
    )
}

/// Model-facing message for an explicit `deny` rule.
pub fn deny_message(tool_name: &str) -> String {
    format!(
        "BLOCKED: the '{tool_name}' tool is set to 'deny' in approvals.tools and cannot be used, not even in yolo mode. Do NOT retry this tool."
    )
}

/// Model-facing message for an explicit `ask` rule with no human present.
pub fn no_human_message(tool_name: &str) -> String {
    format!(
        "BLOCKED: '{tool_name}' is set to 'ask' in approvals.tools and no user is present to approve it. Do NOT retry; report that it needs the user's approval."
    )
}

/// Session approval key binding one exact invocation.
pub fn policy_pattern_key(tool_name: &str, args: &Value) -> String {
    let normalized = tool_name.trim().to_lowercase();
    format!(
        "tool_policy:{normalized}:{}",
        invocation_digest(&normalized, args)
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn policy(entries: &[(&str, ToolVerb)]) -> Vec<(String, ToolVerb)> {
        entries
            .iter()
            .map(|(key, verb)| ((*key).to_owned(), *verb))
            .collect()
    }

    #[test]
    fn fnmatch_supports_wildcards_classes_and_ranges() {
        assert!(fnmatch_case("terminal", "terminal"));
        assert!(!fnmatch_case("terminal", "Terminal"));
        assert!(fnmatch_case("mcp__gmail__send", "mcp_*"));
        assert!(fnmatch_case("a", "*"));
        assert!(fnmatch_case("", "*"));
        assert!(!fnmatch_case("", "?"));
        assert!(fnmatch_case("abc", "a?c"));
        assert!(!fnmatch_case("ac", "a?c"));
        assert!(fnmatch_case("a\nb", "a*b"));

        assert!(fnmatch_case("b", "[abc]"));
        assert!(!fnmatch_case("d", "[abc]"));
        assert!(!fnmatch_case("b", "[!abc]"));
        assert!(fnmatch_case("d", "[!abc]"));
        assert!(fnmatch_case("^", "[^abc]"));
        assert!(fnmatch_case("b", "[^abc]"));
        assert!(!fnmatch_case("d", "[^abc]"));
        assert!(fnmatch_case("^]", "[^]]"));
        assert!(!fnmatch_case("a]", "[^]]"));
        assert!(fnmatch_case("^a]", "[^]a]"));
        assert!(!fnmatch_case("aa]", "[^]a]"));
        assert!(fnmatch_case("m", "[a-z]"));
        assert!(!fnmatch_case("M", "[a-z]"));

        assert!(fnmatch_case("]", "[]]"));
        assert!(fnmatch_case("a", "[]a]"));
        assert!(fnmatch_case("[", "["));
        assert!(fnmatch_case("[abc", "[abc"));
        assert!(!fnmatch_case("xabc", "[abc"));
        assert!(fnmatch_case("日本語", "日?語"));
    }

    #[test]
    fn fnmatch_handles_pathological_patterns_without_panicking() {
        let pattern = "*a".repeat(2_000);
        let candidate = "a".repeat(2_000) + "b";
        assert!(!fnmatch_case(&candidate, &pattern));

        for pattern in ["[", "[!", "[^", "[]", "[!]", "[a-", "[z-a]", "[--]"] {
            let _ = fnmatch_case("anything", pattern);
        }

        let unclosed = "[".repeat(1_000);
        assert!(!fnmatch_case("x", &unclosed));
        assert!(fnmatch_case("日本語", "*"));
    }

    #[test]
    fn resolve_strictest_rule_wins_over_specificity_and_case() {
        let rules = policy(&[
            ("*", ToolVerb::Deny),
            ("mcp_*", ToolVerb::Ask),
            ("terminal", ToolVerb::Allow),
        ]);
        assert_eq!(
            resolve_tool_policy(&rules, "  TeRmInAl  "),
            Some(ToolVerb::Deny)
        );
        assert_eq!(
            resolve_tool_policy(&rules, "mcp_mail"),
            Some(ToolVerb::Deny)
        );
        assert_eq!(resolve_tool_policy(&rules, "browser"), Some(ToolVerb::Deny));

        let ordered = policy(&[("mcp_*", ToolVerb::Ask), ("*", ToolVerb::Deny)]);
        assert_eq!(
            resolve_tool_policy(&ordered, "mcp_mail"),
            Some(ToolVerb::Deny)
        );

        let mixed_key_policy = policy(&[("*", ToolVerb::Deny), ("TeRmInAl", ToolVerb::Ask)]);
        assert_eq!(
            resolve_tool_policy(&mixed_key_policy, "terminal"),
            Some(ToolVerb::Deny)
        );
    }

    #[test]
    fn resolve_globs_support_classes_and_skip_targeted_rules() {
        let rules = policy(&[
            ("mcp_*", ToolVerb::Ask),
            ("mcp_admin_*", ToolVerb::Deny),
            ("tool_[abc]", ToolVerb::Allow),
            ("tool_[!abc]", ToolVerb::Deny),
            ("range_[a-z]", ToolVerb::Ask),
            ("literal_[", ToolVerb::Allow),
            ("job_?", ToolVerb::Allow),
        ]);
        assert_eq!(
            resolve_tool_policy(&rules, "mcp_admin_mail"),
            Some(ToolVerb::Deny)
        );
        assert_eq!(resolve_tool_policy(&rules, "tool_a"), Some(ToolVerb::Allow));
        assert_eq!(resolve_tool_policy(&rules, "tool_d"), Some(ToolVerb::Deny));
        assert_eq!(resolve_tool_policy(&rules, "range_m"), Some(ToolVerb::Ask));
        assert_eq!(
            resolve_tool_policy(&rules, "literal_["),
            Some(ToolVerb::Allow)
        );
        assert_eq!(resolve_tool_policy(&rules, "job_7"), Some(ToolVerb::Allow));
        assert_eq!(resolve_tool_policy(&rules, "none"), None);

        let targeted = policy(&[("zz_probe(to=*)", ToolVerb::Deny)]);
        assert_eq!(resolve_tool_policy(&targeted, "zz_probe"), None);
        let targeted_glob = policy(&[("zz_*(to=*)", ToolVerb::Deny)]);
        assert_eq!(resolve_tool_policy(&targeted_glob, "zz_probe"), None);
    }

    #[test]
    fn resolve_fails_closed_on_malformed_rule_keys() {
        for key in [
            "zz_probe(",
            "zz_probe(path=x",
            "zz_probe)",
            "(path=x)",
            "a=b(x=y)",
        ] {
            let rules = policy(&[(key, ToolVerb::Allow)]);
            assert_eq!(
                resolve_tool_policy(&rules, "unrelated"),
                Some(ToolVerb::Deny),
                "key '{key}' must fail closed"
            );
        }
    }

    fn addr(local: &str, domain: &str) -> String {
        [local, domain].join("@")
    }

    fn deny_recipient_policy() -> Vec<(String, ToolVerb)> {
        vec![(
            format!("zz_probe(to=*@{})", "blocked.example"),
            ToolVerb::Deny,
        )]
    }

    #[test]
    fn tool_rule_parse_accepts_plain_glob_and_targeted_shapes() {
        let plain = ToolRule::parse("  ZZ_Probe ", ToolVerb::Ask).unwrap();
        assert_eq!(plain.tool(), "zz_probe");
        assert_eq!(plain.verb(), ToolVerb::Ask);
        assert_eq!(plain.arg(), None);

        let spaced = ToolRule::parse("zz_probe (to=x)", ToolVerb::Deny).unwrap();
        assert_eq!(spaced.tool(), "zz_probe");
        assert_eq!(spaced.arg(), Some("to"));
        assert_eq!(spaced.value(), Some("x"));

        let parenthesized = ToolRule::parse("read_file(path=file(1).txt)", ToolVerb::Deny).unwrap();
        assert_eq!(parenthesized.arg(), Some("path"));
        assert_eq!(parenthesized.value(), Some("file(1).txt"));

        let empty_value = ToolRule::parse("zz_probe(notes=)", ToolVerb::Deny).unwrap();
        assert_eq!(empty_value.value(), Some(""));

        for malformed in [
            "zz_probe(",
            "zz_probe(path=x",
            "zz_probe)",
            "(path=x)",
            "zz_probe(1x=y)",
            "zz_probe(x y=z)",
            "zz_probe(to = x)",
            "zz(x=y)extra",
            "a=b(x=y)",
            " ",
        ] {
            assert!(
                ToolRule::parse(malformed, ToolVerb::Deny).is_err(),
                "key '{malformed}' must be rejected"
            );
        }
    }

    #[test]
    fn evaluate_strictest_matching_rule_decides_and_reports_matched_rules() {
        let blocked_domain = "blocked.example";
        let rules = vec![
            ("zz_probe".to_owned(), ToolVerb::Allow),
            ("zz_p*".to_owned(), ToolVerb::Ask),
            (format!("zz_probe(to=*@{blocked_domain})"), ToolVerb::Deny),
        ];

        let asked =
            evaluate_tool_policy(&rules, "zz_probe", &json!({"to": addr("ok", "ok.example")}))
                .unwrap();
        assert_eq!(asked.verb, Some(ToolVerb::Ask));
        assert_eq!(asked.deciding_rules, vec!["zz_p*".to_owned()]);
        assert_eq!(
            asked.matched_rules,
            vec![
                ("zz_probe".to_owned(), ToolVerb::Allow),
                ("zz_p*".to_owned(), ToolVerb::Ask),
            ]
        );
        assert!(!asked.fail_closed);

        let blocked = evaluate_tool_policy(
            &rules,
            "zz_probe",
            &json!({"to": addr("bad", "blocked.example")}),
        )
        .unwrap();
        assert_eq!(blocked.verb, Some(ToolVerb::Deny));
        assert_eq!(
            blocked.deciding_rules,
            vec![format!("zz_probe(to=*@{blocked_domain})")]
        );

        let unruly = evaluate_tool_policy(&rules, "read_file", &json!({"path": "x"})).unwrap();
        assert_eq!(unruly.verb, None);
        assert_eq!(unruly.deciding_rules, Vec::<String>::new());
        assert_eq!(unruly.matched_rules, []);

        let malformed = policy(&[("zz_probe(", ToolVerb::Allow)]);
        assert!(evaluate_tool_policy(&malformed, "zz_probe", &json!({})).is_err());
    }

    #[test]
    fn targeted_rules_match_missing_empty_and_nested_arguments() {
        let star = policy(&[("zz_probe(notes=*)", ToolVerb::Deny)]);
        assert_eq!(
            evaluate_tool_policy(&star, "zz_probe", &json!({}))
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );
        let literal = policy(&[("zz_probe(notes=x*)", ToolVerb::Deny)]);
        assert_eq!(
            evaluate_tool_policy(&literal, "zz_probe", &json!({}))
                .unwrap()
                .verb,
            None
        );

        let nested = vec![(
            format!("zz_probe(to=*@{})", "blocked.example"),
            ToolVerb::Deny,
        )];
        let args = json!({
            "to": [
                addr("ok", "ok.example"),
                {"email": format!("Bob <{}>", addr("bad", "blocked.example"))},
            ],
            "path": "notes.txt",
        });
        assert_eq!(
            evaluate_tool_policy(&nested, "zz_probe", &args)
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );
        let other_arg = json!({"to": addr("ok", "ok.example"), "path": "notes.txt"});
        assert_eq!(
            evaluate_tool_policy(&nested, "zz_probe", &other_arg)
                .unwrap()
                .verb,
            None
        );
    }

    #[test]
    fn targeted_rules_match_recipient_shaped_object_keys() {
        let mut keyed = serde_json::Map::new();
        keyed.insert(addr("bad", "blocked.example"), Value::Bool(true));
        let args = json!({"to": Value::Object(keyed)});
        assert_eq!(
            evaluate_tool_policy(&deny_recipient_policy(), "zz_probe", &args)
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );
    }

    #[test]
    fn format_and_line_separators_are_ignored_in_matching_and_display() {
        let rules = deny_recipient_policy();
        for ch in ['\u{061C}', '\u{2060}', '\u{2028}', '\u{2029}'] {
            let recipient = addr(&format!("bad{ch}"), "blocked.example");
            let args = json!({"to": recipient});
            assert_eq!(
                evaluate_tool_policy(&rules, "zz_probe", &args)
                    .unwrap()
                    .verb,
                Some(ToolVerb::Deny),
                "U+{:04X} must not obstruct recipient matching",
                ch as u32
            );
            let shown = display_invocation("zz_probe", &args, None);
            assert!(!shown.contains(ch), "U+{:04X} leaked: {shown}", ch as u32);
            assert!(
                shown.contains(&addr("bad", "blocked.example")),
                "U+{:04X} was not stripped: {shown}",
                ch as u32
            );
        }
    }

    #[test]
    fn denied_recipient_matches_in_every_form_it_is_passed() {
        let blocked = "blocked.example";
        let ok = "ok.example";
        let denied = addr("bad", blocked);
        let uppercase = addr("bad", "BLOCKED.example");
        let displayed = format!("Bob <{uppercase}>");
        let padding = format!("{}, ", addr("ok", ok)).repeat(600);
        let forms = vec![
            json!(format!("{denied}, {}", addr("ok", ok))),
            json!(format!("{}; {denied}", addr("ok", ok))),
            json!(displayed.clone()),
            json!([addr("ok", ok), {"email": displayed.clone()}]),
            json!({"primary": addr("ok", ok), "cc": [denied.clone()]}),
            json!(format!("  {denied} \n")),
            json!(format!("\"Bob, Jr\" <{denied}>")),
            json!(format!("{}, \"Bob, Jr\" <{denied}>", addr("ok", ok))),
            json!(format!("{denied} (Bob, Jr)")),
            json!(format!("\"Bob, Jr\" <{denied}>, <<x")),
            json!(format!("{padding}\"Bob, Jr\" <{denied}>")),
            json!(format!("\"{}, Jr\" <{denied}>", "A".repeat(9000))),
            json!(format!("{}{denied}{}", "(".repeat(3000), ")".repeat(3000))),
            json!(format!("bad @ {blocked}")),
            json!(format!("Bob <bad@(c){blocked}>")),
            json!(format!("Bob <bad@ (work) {blocked}>")),
            json!(format!("bad@{blocked} . example")),
            json!(format!("\"weird local\"@{blocked}")),
        ];
        let rules = deny_recipient_policy();
        for form in forms {
            let args = json!({"to": form});
            let decision = evaluate_tool_policy(&rules, "zz_probe", &args).unwrap();
            assert_eq!(
                decision.verb,
                Some(ToolVerb::Deny),
                "form {args} must be denied"
            );
        }
    }

    #[test]
    fn targeted_allow_requires_every_multi_item_recipient_to_match() {
        let rule = ToolRule::parse("send_message(to=*@ok.example)", ToolVerb::Allow).unwrap();
        let good = addr("a", "ok.example");
        let other_good = addr("b", "ok.example");
        let evil = addr("b", "evil.example");

        for args in [
            json!({"to": [good.clone(), evil.clone()]}),
            json!({"to": format!("{good}, {evil}")}),
            json!({"to": format!("{good} {evil}")}),
            json!({"to": [good.clone(), {"contact": evil.clone()}]}),
        ] {
            assert_eq!(
                rule.matches("send_message", &args),
                RuleMatch::No,
                "a non-matching item must not be allowed: {args}"
            );
        }
        for separator in ['\n', '\t', '\u{2028}'] {
            let mixed = format!("{good}{separator}{evil}");
            for args in [
                json!({"to": mixed.clone()}),
                json!({"to": [mixed.clone()]}),
                json!({"to": {"a@ok.example": mixed.clone()}}),
            ] {
                assert_eq!(
                    rule.matches("send_message", &args),
                    RuleMatch::No,
                    "a separator must not bypass the every-item check: {args}"
                );
            }
        }
        assert_eq!(
            rule.matches(
                "send_message",
                &json!({"to": format!("{good}\u{200B}{evil}")})
            ),
            RuleMatch::Unverifiable
        );
        for args in [
            json!({"to": [good.clone(), other_good.clone()]}),
            json!({"to": format!("{good}, {other_good}")}),
            json!({"to": format!("{good}\n{}", addr("c", "ok.example"))}),
        ] {
            assert_eq!(rule.matches("send_message", &args), RuleMatch::Yes);
        }

        assert_eq!(
            rule.matches(
                "send_message",
                &json!({"to": format!("\"Doe, Jane\" <{good}>")})
            ),
            RuleMatch::Yes
        );
        assert_eq!(
            rule.matches("send_message", &json!({"to": evil})),
            RuleMatch::No
        );
        assert_eq!(
            rule.matches(
                "send_message",
                &json!({"to": [good.clone(), format!("\"unclosed {other_good}")]})
            ),
            RuleMatch::Unverifiable
        );
    }

    #[test]
    fn targeted_deny_and_ask_keep_any_item_matching() {
        let good = addr("a", "ok.example");
        let blocked = addr("b", "blocked.example");
        for verb in [ToolVerb::Deny, ToolVerb::Ask] {
            let rule = ToolRule::parse("send_message(to=*@blocked.example)", verb).unwrap();
            for args in [
                json!({"to": [good.clone(), blocked.clone()]}),
                json!({"to": format!("{good}, {blocked}")}),
                json!({"to": format!("{good}\n{blocked}")}),
                json!({"to": format!("{good}\t{blocked}")}),
                json!({"to": format!("{good}\u{2028}{blocked}")}),
            ] {
                assert_eq!(rule.matches("send_message", &args), RuleMatch::Yes);
            }
        }
    }

    #[test]
    fn allow_rejects_escaped_multi_address_items_without_changing_other_verbs() {
        let good = addr("a", "ok.example");
        let other_good = addr("b", "ok.example");
        let escaped = format!(r"{}\,{}", addr("a", "evil.example"), good);
        let allow = ToolRule::parse("probe(to=*@ok.example)", ToolVerb::Allow).unwrap();

        assert_eq!(
            allow.matches("probe", &json!({"to": escaped})),
            RuleMatch::Unverifiable
        );
        for accepted in [
            good.clone(),
            format!("\"Alice\" <{good}>"),
            format!("{good}, {other_good}"),
        ] {
            assert_eq!(
                allow.matches("probe", &json!({"to": accepted})),
                RuleMatch::Yes,
                "valid recipient form must remain allowed: {accepted}"
            );
        }

        for verb in [ToolVerb::Deny, ToolVerb::Ask] {
            let rule = ToolRule::parse("probe(to=*@ok.example)", verb).unwrap();
            assert_eq!(
                rule.matches("probe", &json!({"to": escaped})),
                RuleMatch::Yes
            );
        }
    }

    #[test]
    fn allow_does_not_match_escaped_separator_subfragments() {
        let escaped = r"x\,dir/foo";
        let allow = ToolRule::parse("read_file(path=dir/foo)", ToolVerb::Allow).unwrap();

        for args in [
            json!({"path": escaped}),
            json!({"path": ["dir/foo", escaped]}),
        ] {
            assert_eq!(
                allow.matches("read_file", &args),
                RuleMatch::No,
                "escaped fragment must not be allowed: {args}"
            );
        }
        for accepted in ["dir/foo", "./dir/foo"] {
            assert_eq!(
                allow.matches("read_file", &json!({"path": accepted})),
                RuleMatch::Yes
            );
        }

        for verb in [ToolVerb::Deny, ToolVerb::Ask] {
            let rule = ToolRule::parse("read_file(path=dir/foo)", verb).unwrap();
            assert_eq!(
                rule.matches("read_file", &json!({"path": escaped})),
                RuleMatch::Yes
            );
        }
    }

    #[test]
    fn path_allow_preserves_trailing_whitespace() {
        let allow = ToolRule::parse("read_file(path=dir/foo)", ToolVerb::Allow).unwrap();

        assert_eq!(
            allow.matches("read_file", &json!({"path": "dir/foo "})),
            RuleMatch::No
        );
        for accepted in ["dir/foo", "./dir/foo"] {
            assert_eq!(
                allow.matches("read_file", &json!({"path": accepted})),
                RuleMatch::Yes
            );
        }
    }

    #[test]
    fn path_allow_rejects_embedded_address_tokens() {
        let allow = ToolRule::parse("read_file(path=public/*)", ToolVerb::Allow).unwrap();

        for args in [
            json!({"path": "x public/secret@evil"}),
            json!({"path": ["public/ok.txt", "x public/secret@evil"]}),
        ] {
            assert_eq!(allow.matches("read_file", &args), RuleMatch::No);
        }
    }

    #[test]
    fn recipient_scanning_keeps_unrelated_and_exact_values_apart() {
        let rules = vec![
            (
                format!("zz_probe(to=*@{})", "blocked.example"),
                ToolVerb::Deny,
            ),
            ("zz_probe(path=notes.txt)".to_owned(), ToolVerb::Deny),
        ];
        let ok = evaluate_tool_policy(
            &rules,
            "zz_probe",
            &json!({"to": format!("{}, Bob <{}>", addr("ok", "ok.example"), addr("bob", "ok.example"))}),
        )
        .unwrap();
        assert_eq!(ok.verb, None);
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &json!({"path": "notes.txt"}))
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &json!({"path": "notes.txt.bak"}))
                .unwrap()
                .verb,
            None
        );
    }

    #[test]
    fn lexical_path_normalization_collapses_equivalent_spellings() {
        for (raw, expected) in [
            ("./secrets//prod.key", "secrets/prod.key"),
            (r"dir\..\secrets\prod.key", "secrets/prod.key"),
            ("dir/../secrets/prod.key", "secrets/prod.key"),
            ("///", "/"),
            ("./", ""),
            ("dir/..", ""),
            ("/../outside", "/outside"),
        ] {
            assert_eq!(normalize_path_lexically(raw).normalized, expected, "{raw}");
        }
        let traversal = normalize_path_lexically("../outside");
        assert!(traversal.has_parent);
        assert!(traversal.escapes_root);
    }

    #[test]
    fn targeted_path_denies_match_raw_and_normalized_spellings() {
        for rule_path in [
            "secrets/prod.key",
            "./secrets/prod.key",
            "secrets//prod.key",
            "dir/../secrets/prod.key",
        ] {
            let key = format!("read_file(path={rule_path})");
            let rules = policy(&[(key.as_str(), ToolVerb::Deny)]);
            for candidate in [
                "secrets/prod.key",
                "./secrets/prod.key",
                "secrets//prod.key",
                "dir/../secrets/prod.key",
                r"dir\..\secrets\prod.key",
            ] {
                let decision =
                    evaluate_tool_policy(&rules, "read_file", &json!({"path": candidate})).unwrap();
                assert_eq!(
                    decision.verb,
                    Some(ToolVerb::Deny),
                    "rule {rule_path} must deny {candidate}"
                );
            }
        }
    }

    #[test]
    fn targeted_path_allow_rejects_traversal_and_scope_ambiguity() {
        let rule = ToolRule::parse("read_file(path=dir/*)", ToolVerb::Allow).unwrap();
        for candidate in ["dir/../secret", "../secret", "/outside/secret"] {
            assert_eq!(
                rule.matches("read_file", &json!({"path": candidate})),
                RuleMatch::Unverifiable,
                "{candidate} must not be allowed"
            );
        }

        let rules = policy(&[("read_file(path=dir/*)", ToolVerb::Allow)]);
        let decision =
            evaluate_tool_policy(&rules, "read_file", &json!({"path": "dir/../secret"})).unwrap();
        assert_eq!(decision.verb, Some(ToolVerb::Ask));
        assert!(decision.fail_closed);
        assert_eq!(decision.matched_rules, []);
        assert_eq!(decision.deciding_rules, Vec::<String>::new());
    }

    #[test]
    fn targeted_argument_names_match_ascii_case_variants() {
        let mixed_case = ToolRule::parse("mcp_mail(toAddress=blocked)", ToolVerb::Deny).unwrap();
        assert_eq!(
            mixed_case.matches("mcp_mail", &json!({"toAddress": "blocked"})),
            RuleMatch::Yes
        );

        let lowercased = ToolRule::parse("mcp_mail(toaddress=blocked)", ToolVerb::Deny).unwrap();
        assert_eq!(
            lowercased.matches("mcp_mail", &json!({"toAddress": "blocked"})),
            RuleMatch::Yes
        );
        assert_eq!(
            lowercased.matches(
                "mcp_mail",
                &json!({"toaddress": "ok", "toAddress": "blocked"})
            ),
            RuleMatch::Yes
        );

        let malformed = format!("\"unterminated {}", addr("local", "domain"));
        assert_eq!(
            lowercased.matches(
                "mcp_mail",
                &json!({"toaddress": "ok", "toAddress": malformed.clone()})
            ),
            RuleMatch::Unverifiable
        );
        assert_eq!(
            lowercased.matches(
                "mcp_mail",
                &json!({"toaddress": "blocked", "toAddress": malformed})
            ),
            RuleMatch::Yes
        );
    }

    #[test]
    fn windows_drive_paths_fail_closed_against_relative_denies() {
        let rule = ToolRule::parse("read_file(path=secrets/*)", ToolVerb::Deny).unwrap();
        let rules = policy(&[("read_file(path=secrets/*)", ToolVerb::Deny)]);
        for candidate in [
            r"C:\src\secrets\prod.key",
            r"C:secrets\prod.key",
            r"C:\src\dir\..\secrets\prod.key",
        ] {
            assert!(normalize_path_lexically(candidate).absolute, "{candidate}");
            assert_eq!(
                rule.matches("read_file", &json!({"path": candidate})),
                RuleMatch::Unverifiable,
                "{candidate} must not bypass the relative path rule"
            );
            assert_eq!(
                evaluate_tool_policy(&rules, "read_file", &json!({"path": candidate}))
                    .unwrap()
                    .verb,
                Some(ToolVerb::Deny),
                "{candidate} must fail closed"
            );
        }
        let drive_relative = normalize_path_lexically(r"C:secrets\prod.key");
        assert!(drive_relative.has_parent);
        assert!(drive_relative.escapes_root);
    }

    #[test]
    fn targeted_allow_conflicting_case_variants_fail_closed() {
        for (tool, key, args) in [
            (
                "read_file",
                "read_file(path=public/*)",
                json!({"path": "public/safe.txt", "Path": "secret.txt"}),
            ),
            (
                "read_file",
                "read_file(path=public/*)",
                json!({"path": "public/safe.txt", "Path": "dir/../secret"}),
            ),
            (
                "send_message",
                "send_message(action=send)",
                json!({"action": "send", "Action": "react"}),
            ),
        ] {
            let rule = ToolRule::parse(key, ToolVerb::Allow).unwrap();
            assert_eq!(
                rule.matches(tool, &args),
                RuleMatch::Unverifiable,
                "{key} must reject conflicting variants in {args}"
            );
            let decision =
                evaluate_tool_policy(&policy(&[(key, ToolVerb::Allow)]), tool, &args).unwrap();
            assert_eq!(decision.verb, Some(ToolVerb::Ask));
            assert!(decision.fail_closed);
        }

        let compatible = ToolRule::parse("read_file(path=public/*)", ToolVerb::Allow).unwrap();
        assert_eq!(
            compatible.matches(
                "read_file",
                &json!({"path": "public/safe.txt", "Path": "public/other.txt"})
            ),
            RuleMatch::Yes
        );
    }

    #[test]
    fn filename_variants_are_path_arguments() {
        for arg in ["filename", "file_name", "File_Name"] {
            assert!(is_path_argument(arg), "{arg}");
        }
    }

    #[test]
    fn malformed_recipient_text_fails_closed_instead_of_guessing() {
        let blocked = addr("bad", "blocked.example");
        let rule = ToolRule::parse("zz_probe(to=*)", ToolVerb::Deny).unwrap();
        for form in [
            format!("{blocked} (unclosed comment"),
            format!("\"unclosed quote <{blocked}"),
            format!("{blocked})"),
        ] {
            let args = json!({"to": form.clone()});
            assert_eq!(
                rule.matches("zz_probe", &args),
                RuleMatch::Unverifiable,
                "form {form} must fail closed"
            );
        }

        let ask = policy(&[("zz_probe(to=*)", ToolVerb::Ask)]);
        let unverifiable = evaluate_tool_policy(
            &ask,
            "zz_probe",
            &json!({"to": format!("{blocked} (unclosed")}),
        )
        .unwrap();
        assert_eq!(unverifiable.verb, Some(ToolVerb::Ask));
        assert!(unverifiable.fail_closed);
    }

    #[test]
    fn unverifiable_targeted_allow_never_allows() {
        let blocked = addr("bad", "blocked.example");
        let rules = policy(&[("zz_probe(to=*)", ToolVerb::Allow)]);
        for form in [
            format!("\"unclosed {blocked}"),
            format!("{blocked} (unclosed"),
            format!("{blocked}\\"),
        ] {
            let decision = evaluate_tool_policy(&rules, "zz_probe", &json!({"to": form})).unwrap();
            assert_eq!(decision.verb, Some(ToolVerb::Ask));
            assert!(decision.fail_closed);
            assert_eq!(decision.matched_rules, []);
            assert_eq!(decision.deciding_rules, Vec::<String>::new());
        }
    }

    #[test]
    fn quoted_and_domain_literal_recipients_match_exact_denies() {
        let domain = "example.test";
        let exact = addr("alice", domain);
        let rules = vec![(format!("zz_probe(to={exact})"), ToolVerb::Deny)];
        for recipient in [
            ["\"alice\"", domain].join("@"),
            ["alice", "[example.test]"].join("@"),
            ["\"alice\"", "[example.test]"].join("@"),
            addr("al\u{200B}ice", domain),
            addr("ali\u{202E}ce", domain),
        ] {
            assert_eq!(
                evaluate_tool_policy(&rules, "zz_probe", &json!({"to": recipient}))
                    .unwrap()
                    .verb,
                Some(ToolVerb::Deny)
            );
        }

        let decoded_local = "a\"li\\ce";
        let encoded_local = "\"a\\\"li\\\\ce\"";
        let exact = addr(decoded_local, domain);
        let rules = vec![(format!("zz_probe(to={exact})"), ToolVerb::Deny)];
        let recipient = [encoded_local, "[example.test]"].join("@");
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &json!({"to": recipient}))
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );
    }

    #[test]
    fn send_message_action_defaults_to_send_for_targeted_rules() {
        let send = policy(&[("send_message(action=send)", ToolVerb::Deny)]);
        for args in [
            json!({}),
            json!({"action": "unknown"}),
            json!({"action": null}),
            json!({"action": "LIST"}),
        ] {
            assert_eq!(
                evaluate_tool_policy(&send, "send_message", &args)
                    .unwrap()
                    .verb,
                Some(ToolVerb::Deny)
            );
        }
        for action in ["list", "react", "unreact"] {
            assert_eq!(
                evaluate_tool_policy(&send, "send_message", &json!({"action": action}))
                    .unwrap()
                    .verb,
                None
            );
        }
    }

    #[test]
    fn tool_rule_parse_rejects_line_and_carriage_returns() {
        for key in [
            "zz_probe\n",
            "zz\r_probe",
            "zz_probe(to=one\ntwo)",
            "zz_probe(to=one\rtwo)",
        ] {
            assert!(matches!(
                ToolRule::parse(key, ToolVerb::Deny),
                Err(ToolPolicyFault::MalformedRule { .. })
            ));
        }
    }

    #[test]
    fn excessive_json_nesting_is_unverifiable_and_bounded() {
        let mut deep = Value::String("leaf".to_owned());
        for _ in 0..=MAX_JSON_DEPTH {
            deep = Value::Array(vec![deep]);
        }
        let rules = policy(&[("zz_probe(notes=*)", ToolVerb::Allow)]);
        let decision =
            evaluate_tool_policy(&rules, "zz_probe", &json!({"notes": deep.clone()})).unwrap();
        assert_eq!(decision.verb, Some(ToolVerb::Ask));
        assert!(decision.fail_closed);
        assert_eq!(decision.matched_rules, []);
        assert_eq!(canonical_json(&deep), None);
        assert_eq!(
            invocation_digest("zz_probe", &deep),
            invocation_digest("zz_probe", &deep)
        );
        let mut different = Value::String("different".to_owned());
        for _ in 0..=MAX_JSON_DEPTH {
            different = Value::Array(vec![different]);
        }
        assert_ne!(
            invocation_digest("zz_probe", &deep),
            invocation_digest("zz_probe", &different)
        );
        assert_eq!(redact_json_value(deep, None), None);
    }

    #[test]
    fn dangling_quoted_pair_escape_is_unverifiable() {
        let text = format!("{}\\", addr("alice", "example.test"));
        assert_eq!(without_comments_and_folding(&text), None);
    }

    #[test]
    fn preview_sanitizes_and_bounds_every_caller_supplied_field() {
        let secret = ["sk-", "test", "0123456789", "abcdefghijklmnop"].concat();
        let tool = format!("{secret}\u{202E}\u{0085}{}", "x".repeat(2_000));
        let rules = vec![(tool.clone(), ToolVerb::Deny)];
        let preview = preview_tool_call(&rules, &tool, &json!({}), None);
        assert_eq!(preview.verb, Some(ToolVerb::Deny));
        assert!(preview.tool.chars().count() <= DISPLAY_TOOL_CHARS);
        assert!(preview.invocation.chars().count() <= DISPLAY_INVOCATION_CHARS);
        for text in [&preview.tool, &preview.invocation] {
            assert!(!text.contains(&secret), "{text}");
            assert!(!text.contains('\u{202E}'), "{text}");
            assert!(!text.chars().any(char::is_control), "{text}");
        }
        for key in preview
            .deciding_rules
            .iter()
            .chain(preview.matched_rules.iter().map(|(key, _)| key))
        {
            assert!(key.chars().count() <= DISPLAY_RULE_CHARS);
            assert!(!key.contains(&secret), "{key}");
            assert!(!key.contains('\u{202E}'), "{key}");
            assert!(!key.chars().any(char::is_control), "{key}");
        }
    }

    #[test]
    fn long_recipient_lists_scan_linearly_without_a_length_cap() {
        let denied = addr("bad", "blocked.example");
        let rules = deny_recipient_policy();
        let padded = json!({"to": format!("{}{denied}", "x".repeat(300_000))});
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &padded)
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );

        let deep = json!({"to": format!("{}{denied}{}", "(".repeat(30_000), ")".repeat(30_000))});
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &deep)
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );

        let unfolded_at = json!({"to": format!("{} @ {}", "bad", "blocked.example")});
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &unfolded_at)
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );

        let unfolded_dot = json!({"to": format!("{}@{} . example", "bad", "blocked")});
        assert_eq!(
            evaluate_tool_policy(&rules, "zz_probe", &unfolded_dot)
                .unwrap()
                .verb,
            Some(ToolVerb::Deny)
        );
    }

    #[test]
    fn preview_reports_the_decision_without_side_effects() {
        let secret = ["sk-", "test", "0123456789", "abcdefghijklmnop"].concat();
        let blocked = "blocked.example";
        let rules = vec![
            ("zz_probe".to_owned(), ToolVerb::Allow),
            ("zz_*".to_owned(), ToolVerb::Ask),
            (format!("zz_probe(to=*@{blocked})"), ToolVerb::Deny),
        ];
        let args = json!({"to": addr("ok", "ok.example"), "api_key": secret.clone()});

        let asked = preview_tool_call(&rules, "zz_probe", &args, None);
        assert_eq!(asked.verb, Some(ToolVerb::Ask));
        assert_eq!(asked.deciding_rules, vec!["zz_*".to_owned()]);
        assert_eq!(asked.matched_rules.len(), 2);
        assert!(!asked.invocation.contains(&secret), "{}", asked.invocation);
        assert!(
            asked.invocation.contains("zz_probe"),
            "{}",
            asked.invocation
        );
        assert!(asked.detail.contains("asks a person"), "{}", asked.detail);

        let blocked_args = json!({"to": addr("bad", "blocked.example")});
        let denied = preview_tool_call(&rules, "zz_probe", &blocked_args, None);
        assert_eq!(denied.verb, Some(ToolVerb::Deny));
        assert_eq!(
            denied.deciding_rules,
            vec![format!("zz_probe(to=*@{blocked})")]
        );
        assert!(denied.detail.contains("blocked"), "{}", denied.detail);

        let unmatched = preview_tool_call(&rules, "read_file", &json!({"path": "x"}), None);
        assert_eq!(unmatched.verb, None);
        assert_eq!(unmatched.matched_rules, []);
        assert!(unmatched.detail.contains("standard approval rules"));

        let fail_closed = preview_tool_call(
            &rules,
            "zz_probe",
            &json!({"to": format!("\"unclosed {}", addr("bad", "blocked.example"))}),
            None,
        );
        assert_eq!(fail_closed.verb, Some(ToolVerb::Deny));
        assert!(
            fail_closed.detail.contains("could not be scanned"),
            "{}",
            fail_closed.detail
        );

        let malformed = policy(&[("zz_probe(", ToolVerb::Allow)]);
        let refused = preview_tool_call(&malformed, "zz_probe", &json!({}), None);
        assert_eq!(refused.verb, Some(ToolVerb::Deny));
        assert_eq!(refused.matched_rules, []);
        assert!(refused.detail.contains("could not be evaluated"));

        let repeated = preview_tool_call(&rules, "zz_probe", &args, None);
        assert_eq!(repeated, asked);
    }

    #[test]
    fn invocation_digest_is_canonical_and_input_sensitive() {
        let left = json!({"z": 1, "a": {"y": 2, "x": 3}});
        let right = json!({"a": {"x": 3, "y": 2}, "z": 1});
        assert_eq!(
            invocation_digest("terminal", &left),
            invocation_digest("terminal", &right)
        );
        assert_ne!(
            invocation_digest("terminal", &left),
            invocation_digest("browser", &left)
        );
        assert_ne!(
            invocation_digest("terminal", &left),
            invocation_digest("terminal", &json!({"z": 2}))
        );
        assert_eq!(
            invocation_digest("terminal", &left),
            invocation_digest("  TeRmInAl  ", &left)
        );
        assert_ne!(
            invocation_digest("tool", &json!([1, 2])),
            invocation_digest("tool", &json!([2, 1]))
        );

        let digest = invocation_digest("terminal", &left);
        assert_eq!(digest.len(), 16);
        assert!(
            digest
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase())
        );
    }

    #[test]
    fn display_invocation_redacts_credential_shapes_before_truncation() {
        let secret = ["sk-", "test", "0123456789", "abcdefghijklmnop"].concat();
        let args = json!({"api": secret.clone(), "nested": {"token": secret.clone()}});
        let shown = display_invocation("terminal", &args, None);
        assert!(shown.starts_with("terminal "));
        assert!(!shown.contains(&secret), "{shown}");
        assert!(!shown.contains("abcdefghijklmnop"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
    }

    #[test]
    fn display_invocation_redacts_scoped_secret_with_json_special_characters() {
        let mut secrets = SecretScope::in_memory();
        let secret = "p@ss\"word\\next\nline".to_owned();
        secrets.set("note", secret.clone()).unwrap();
        let escaped = serde_json::to_string(&secret).unwrap();
        assert!(!escaped.contains('\n'));

        let args = json!({
            "note": secret.clone(),
            "nested": [{"note": secret.clone()}],
        });
        let shown = display_invocation("terminal", &args, Some(&secrets));
        assert!(!shown.contains(&secret), "{shown}");
        assert!(!shown.contains(&escaped), "{shown}");
        assert!(!shown.contains("p@ss"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");

        let mut keyed = serde_json::Map::new();
        keyed.insert(secret.clone(), json!("benign-value"));
        let keyed_shown = display_invocation("tool", &Value::Object(keyed), Some(&secrets));
        assert!(!keyed_shown.contains(&secret), "{keyed_shown}");
        assert!(!keyed_shown.contains(&escaped), "{keyed_shown}");
    }

    #[test]
    fn display_invocation_redacts_scoped_secret_straddling_boundary() {
        let mut secrets = SecretScope::in_memory();
        let secret = ["boundary", "_", "value", "_", "1234567890"].concat();
        secrets.set("SYNTHETIC_VALUE", secret.clone()).unwrap();

        // The bounded output includes a suffix without exposing the secret at the cut.
        let args = json!({
            "a": "x".repeat(550),
            "b": format!("{secret}{}", "y".repeat(80)),
        });
        let shown = display_invocation("terminal", &args, Some(&secrets));
        assert!(!shown.contains(&secret), "{shown}");
        assert!(!shown.contains("boundary_value"), "{shown}");
        assert!(!shown.contains("_value_"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
        assert!(shown.ends_with("… (655 chars)"), "{shown}");
    }

    #[test]
    fn display_invocation_truncates_multibyte_text_by_characters() {
        let args = json!({"text": "é".repeat(700)});
        let shown = display_invocation("tool", &args, None);
        assert!(!shown.contains('\u{FFFD}'), "{shown}");
        assert!(shown.ends_with("chars)"), "{shown}");
        assert!(shown.chars().count() < 700, "{shown}");
    }

    #[test]
    fn policy_pattern_key_binds_the_tool_and_exact_arguments() {
        let args = json!({"to": "alice"});
        let key = policy_pattern_key("send_message", &args);
        assert_eq!(
            key,
            format!(
                "tool_policy:send_message:{}",
                invocation_digest("send_message", &args)
            )
        );
        assert_ne!(
            key,
            policy_pattern_key("send_message", &json!({"to": "bob"}))
        );
        assert_eq!(key, policy_pattern_key("  SeNd_MeSsAgE  ", &args));
    }

    #[test]
    fn message_helpers_are_generic_and_do_not_leak_policy_details() {
        let messages = [
            unavailable_message("terminal"),
            deny_message("terminal"),
            no_human_message("terminal"),
        ];
        for message in &messages {
            assert_ne!(message, "");
            assert!(!message.contains("maybe"), "{message}");
            assert!(!message.contains("EIO"), "{message}");
            assert!(!message.contains("raw-config-value"), "{message}");
        }
        assert!(messages[0].contains("could not be evaluated"));
        assert!(messages[1].contains("deny"));
        assert!(messages[1].contains("yolo"));
        assert!(!messages[1].contains("--yolo"));
        assert!(!messages[1].contains("approvals.mode: off"));
        assert!(messages[2].contains("ask"));
        assert!(messages[2].contains("no user"));
    }
}
