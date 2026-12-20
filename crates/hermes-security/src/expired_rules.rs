//! Save a rule from an approval that expired unanswered, without running it.
//!
//! An approval prompt that times out is terminal: the command was refused and
//! the waiting call has already returned. The person who missed the window may
//! still want the answer they would have given ("always allow this kind of
//! command") to apply to the next request. This module keeps that possible
//! without reopening the expired action.
//!
//! The persistence contract is transactional:
//!
//! - [`AllowlistFileStore`] reads a bounded JSON object, changes only its
//!   `command_allowlist` key, writes atomically with owner-only permissions on
//!   Unix, and re-reads the persisted document. A serialized document larger
//!   than the byte bound is rejected before anything is written, so repeated
//!   saves cannot grow the file past the bound.
//! - The whole read-merge-write-verify-rollback window holds a process-wide
//!   lock keyed by the canonical configuration path, so concurrent saves on the
//!   same file, even through separate store handles, serialize instead of
//!   interleaving or clobbering one another.
//! - A required write is reported saved only after the re-read holds every
//!   requested entry. If the write, the re-read, or the verification fails, the
//!   file is restored to the exact prior `command_allowlist` state and the
//!   caller receives [`SaveOutcome::NotSaved`], so a failed save never leaves a
//!   grant behind.
//! - [`PriorAllowlistState::Absent`] is distinct from
//!   [`PriorAllowlistState::Present`] with an empty vector and from
//!   [`PriorAllowlistState::FailedConfigRead`]; rolling back an absent key
//!   removes it again instead of writing an empty list over it.
//! - [`ApprovalWhy`] carries the optional one-line reason shown with an approval
//!   prompt. It defaults to `None`, and its nearest-saved-rule match compares
//!   only a bounded prefix of the command and rule so unusually large input
//!   cannot turn the similarity work quadratic.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{Map, Value};
use thiserror::Error;

use crate::path::PathPolicy;
use crate::redact::Redactor;
use crate::tool_policy::fnmatch_case;

/// Configuration key managed by this module.
const ALLOWLIST_KEY: &str = "command_allowlist";

/// Maximum bytes accepted for one configuration document.
const MAX_CONFIG_BYTES: usize = 1_048_576;

/// Maximum characters accepted for one saved rule entry.
const MAX_RULE_KEY_CHARS: usize = 256;

/// Maximum entries accepted in one proposal.
const MAX_RULE_KEYS: usize = 64;

/// Maximum characters compared by the bounded similarity match.
const MAX_SIMILARITY_CHARS: usize = 512;

/// Maximum saved rules inspected for one nearest-rule match.
const MAX_RULES_CONSIDERED: usize = 4_096;

/// Maximum characters retained in one user-facing reason line.
const MAX_WHY_CHARS: usize = 400;

/// Maximum characters retained in one user-facing notice.
const MAX_NOTICE_CHARS: usize = 400;

/// A configuration document could not be read or parsed.
///
/// Callers must fail closed: an unreadable approval policy or allowlist is not
/// an empty or unrestricted one.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("configuration could not be read: {detail}")]
pub struct FailedConfigRead {
    detail: String,
}

impl FailedConfigRead {
    /// Build a failure with a human-readable detail. The detail is sanitized
    /// before it is placed in any user-facing notice.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }

    /// The underlying read failure detail.
    #[must_use]
    pub fn read_error(&self) -> &str {
        &self.detail
    }
}

/// Sentinel type marking a key that was absent from the prior configuration.
///
/// The sentinel is deliberately not an empty list or `None`: it survives
/// cloning as its own value, so a rollback cannot mistake a copied sentinel for
/// a present list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct AbsentSentinel;

/// The shared absent-key sentinel.
pub const ABSENT: AbsentSentinel = AbsentSentinel;

/// The exact prior state of the `command_allowlist` key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PriorAllowlistState {
    /// The key was absent; rollback must remove it again.
    Absent(AbsentSentinel),
    /// The key was a list of strings, possibly empty.
    Present(Vec<String>),
    /// The configuration could not be read; no write may be attempted.
    FailedConfigRead(FailedConfigRead),
}

impl PriorAllowlistState {
    /// The absent-key state.
    #[must_use]
    pub fn absent() -> Self {
        Self::Absent(ABSENT)
    }

    /// A present list state, including an empty list.
    #[must_use]
    pub fn present(entries: Vec<String>) -> Self {
        Self::Present(entries)
    }

    /// Whether the key was absent.
    #[must_use]
    pub fn is_absent(&self) -> bool {
        matches!(self, Self::Absent(_))
    }

    /// The prior list, when the key was present.
    #[must_use]
    pub fn entries(&self) -> Option<&[String]> {
        match self {
            Self::Present(entries) => Some(entries),
            Self::Absent(_) | Self::FailedConfigRead(_) => None,
        }
    }

    /// Whether reading the prior configuration failed.
    #[must_use]
    pub fn is_failed(&self) -> bool {
        matches!(self, Self::FailedConfigRead(_))
    }
}

/// A bounded configuration document that preserves every key it does not
/// manage.
///
/// The document is a JSON object. JSON is a YAML subset, and using a typed
/// object keeps unrelated configuration intact when the allowlist changes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AllowlistConfig {
    values: Map<String, Value>,
}

impl AllowlistConfig {
    /// Parse a configuration document from JSON text.
    ///
    /// Empty text is an empty document. Text larger than the configured bound,
    /// invalid JSON, or a non-object root fails closed.
    pub fn from_json(raw: &str) -> Result<Self, FailedConfigRead> {
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(FailedConfigRead::new(
                "configuration is larger than the supported limit",
            ));
        }
        if raw.trim().is_empty() {
            return Ok(Self::default());
        }
        let parsed: Value = serde_json::from_str(raw).map_err(|error| {
            FailedConfigRead::new(format!("configuration is not valid JSON: {error}"))
        })?;
        match parsed {
            Value::Object(values) => Ok(Self { values }),
            _ => Err(FailedConfigRead::new(
                "configuration root must be an object",
            )),
        }
    }

    /// Serialize the document as pretty JSON with a trailing newline.
    pub fn to_json_string(&self) -> Result<String, FailedConfigRead> {
        let document = Value::Object(self.values.clone());
        let mut text = serde_json::to_string_pretty(&document).map_err(|error| {
            FailedConfigRead::new(format!("configuration cannot be serialized: {error}"))
        })?;
        text.push('\n');
        Ok(text)
    }

    /// Read the exact prior `command_allowlist` state.
    #[must_use]
    pub fn command_allowlist(&self) -> PriorAllowlistState {
        match self.values.get(ALLOWLIST_KEY) {
            None => PriorAllowlistState::absent(),
            Some(Value::Null) => PriorAllowlistState::present(Vec::new()),
            Some(Value::Array(items)) => parse_string_array(items),
            Some(Value::String(legacy)) => parse_legacy_string(legacy),
            Some(_) => invalid_allowlist("command_allowlist must be a list of strings"),
        }
    }

    /// Replace `command_allowlist` with exactly these entries.
    pub fn set_command_allowlist(&mut self, entries: &[String]) {
        let values = entries
            .iter()
            .cloned()
            .map(Value::String)
            .collect::<Vec<_>>();
        self.values
            .insert(ALLOWLIST_KEY.to_owned(), Value::Array(values));
    }

    /// Remove the `command_allowlist` key entirely.
    pub fn remove_command_allowlist(&mut self) {
        self.values.remove(ALLOWLIST_KEY);
    }

    /// Restore the exact prior state, including key absence.
    pub fn restore_prior(&mut self, prior: &PriorAllowlistState) {
        match prior {
            PriorAllowlistState::Absent(_) => self.remove_command_allowlist(),
            PriorAllowlistState::Present(entries) => self.set_command_allowlist(entries),
            PriorAllowlistState::FailedConfigRead(_) => {}
        }
    }

    /// Whether the document's allowlist already contains this exact entry.
    #[must_use]
    pub fn contains_rule(&self, rule: &str) -> bool {
        self.command_allowlist()
            .entries()
            .is_some_and(|entries| entries.iter().any(|entry| entry == rule))
    }
}

fn parse_string_array(items: &[Value]) -> PriorAllowlistState {
    let mut entries = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::String(entry) => entries.push(entry.clone()),
            _ => return invalid_allowlist("command_allowlist must contain only strings"),
        }
    }
    PriorAllowlistState::present(entries)
}

fn parse_legacy_string(text: &str) -> PriorAllowlistState {
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Array(items)) => parse_string_array(&items),
        _ => invalid_allowlist("legacy command_allowlist string is not a list of strings"),
    }
}

fn invalid_allowlist(detail: impl Into<String>) -> PriorAllowlistState {
    PriorAllowlistState::FailedConfigRead(FailedConfigRead::new(detail))
}

/// Why a proposed rule entry is rejected before it reaches the allowlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum RuleValidationError {
    /// The entry was empty after trimming.
    #[error("rule entry is empty")]
    Empty,
    /// The entry exceeded the per-rule character bound.
    #[error("rule entry is too long")]
    TooLong,
    /// The entry contained a control character.
    #[error("rule entry contains a control character")]
    ControlCharacter,
    /// The entry contained an invisible or bidirectional Unicode character.
    #[error("rule entry contains an invisible or bidirectional character")]
    InvisibleCharacter,
    /// The entry contained shell syntax that could broaden the rule unsafely.
    #[error("rule entry contains unsafe shell syntax")]
    UnsafeSyntax,
    /// The entry was only wildcard syntax and could match everything.
    #[error("rule entry is an unrestricted wildcard")]
    UnrestrictedWildcard,
}

/// Validate one rule entry for length and shell safety.
///
/// Entries are exact detector descriptions or narrow command globs. A wildcard
/// that consists only of glob punctuation, ignoring any whitespace separating
/// the punctuation, is rejected because it would match every command, and
/// shell operators are rejected because they could turn a saved pattern into an
/// unrelated compound command. Invisible and bidirectional Unicode characters
/// are rejected because they can hide or reorder the entry's visible shape.
pub fn validate_rule_pattern(rule: &str) -> Result<(), RuleValidationError> {
    let head = bounded_head(rule, MAX_RULE_KEY_CHARS.saturating_add(1));
    if head.chars().count() > MAX_RULE_KEY_CHARS {
        return Err(RuleValidationError::TooLong);
    }
    let trimmed = head.trim();
    if trimmed.is_empty() {
        return Err(RuleValidationError::Empty);
    }
    if trimmed.chars().any(char::is_control) {
        return Err(RuleValidationError::ControlCharacter);
    }
    if trimmed.chars().any(is_invisible_or_bidi) {
        return Err(RuleValidationError::InvisibleCharacter);
    }
    if trimmed.chars().any(|character| {
        matches!(
            character,
            ';' | '|' | '&' | '<' | '>' | '`' | '$' | '(' | ')' | '{' | '}'
        )
    }) {
        return Err(RuleValidationError::UnsafeSyntax);
    }
    if trimmed
        .chars()
        .filter(|character| !character.is_whitespace())
        .all(|character| matches!(character, '*' | '?' | '[' | ']' | '!'))
    {
        return Err(RuleValidationError::UnrestrictedWildcard);
    }
    Ok(())
}

/// Coarse result of a save request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveStatus {
    /// At least one new entry was written and verified.
    Saved,
    /// Every requested entry was already present.
    AlreadyCovered,
    /// Nothing was written, or a write could not be verified and was rolled back.
    NotSaved,
}

/// Outcome of a transactional allowlist save.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SaveOutcome {
    /// The entries were written and, when required, verified on disk.
    Saved {
        /// The requested entries, deduplicated and ordered.
        pattern_keys: Vec<String>,
        /// Sanitized user-facing summary.
        notice: String,
    },
    /// Every requested entry was already in the saved allowlist.
    AlreadyCovered {
        /// The requested entries, deduplicated and ordered.
        pattern_keys: Vec<String>,
        /// Sanitized user-facing summary.
        notice: String,
    },
    /// Nothing was saved. Any unverified write was rolled back.
    NotSaved {
        /// Sanitized user-facing summary.
        notice: String,
    },
}

impl SaveOutcome {
    /// The coarse status of this outcome.
    #[must_use]
    pub fn status(&self) -> SaveStatus {
        match self {
            Self::Saved { .. } => SaveStatus::Saved,
            Self::AlreadyCovered { .. } => SaveStatus::AlreadyCovered,
            Self::NotSaved { .. } => SaveStatus::NotSaved,
        }
    }

    /// Whether at least one new entry was saved.
    #[must_use]
    pub fn is_saved(&self) -> bool {
        matches!(self, Self::Saved { .. })
    }

    /// Whether the requested rule is already covered.
    #[must_use]
    pub fn is_already_covered(&self) -> bool {
        matches!(self, Self::AlreadyCovered { .. })
    }

    /// The sanitized user-facing notice.
    #[must_use]
    pub fn notice(&self) -> &str {
        match self {
            Self::Saved { notice, .. }
            | Self::AlreadyCovered { notice, .. }
            | Self::NotSaved { notice } => notice,
        }
    }

    /// The requested entries, or an empty slice when nothing was requested.
    #[must_use]
    pub fn pattern_keys(&self) -> &[String] {
        match self {
            Self::Saved { pattern_keys, .. } | Self::AlreadyCovered { pattern_keys, .. } => {
                pattern_keys
            }
            Self::NotSaved { .. } => &[],
        }
    }

    fn saved(pattern_keys: Vec<String>, notice: impl AsRef<str>) -> Self {
        Self::Saved {
            pattern_keys,
            notice: sanitize_line(notice.as_ref(), MAX_NOTICE_CHARS),
        }
    }

    fn already_covered(pattern_keys: Vec<String>, notice: impl AsRef<str>) -> Self {
        Self::AlreadyCovered {
            pattern_keys,
            notice: sanitize_line(notice.as_ref(), MAX_NOTICE_CHARS),
        }
    }

    fn not_saved(notice: impl AsRef<str>) -> Self {
        Self::NotSaved {
            notice: sanitize_line(notice.as_ref(), MAX_NOTICE_CHARS),
        }
    }
}

/// Policy layer that asked for the approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalLayer {
    /// The manual approval policy required a decision.
    Manual,
    /// The smart approval policy escalated the command.
    SmartEscalated,
    /// A smart DENY override allowed only a one-time decision.
    SmartDenied,
    /// The command could be approved only for one run.
    OneRun,
}

impl ApprovalLayer {
    /// Stable identifier for the layer.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::SmartEscalated => "smart_escalated",
            Self::SmartDenied => "smart_denied",
            Self::OneRun => "one_run",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Manual => "The manual approval policy requires a decision.",
            Self::SmartEscalated => "The smart approval policy escalated this command.",
            Self::SmartDenied => "A smart DENY override permits only a one-time decision.",
            Self::OneRun => "This command can be approved only for one run.",
        }
    }
}

/// Optional one-line reason attached to an approval prompt.
///
/// The inner explanation is private: build values with
/// [`ApprovalWhy::default`], [`ApprovalWhy::new`], or [`ApprovalWhy::for_prompt`]
/// and read them with [`ApprovalWhy::as_deref`], [`ApprovalWhy::is_none`], or
/// [`ApprovalWhy::into_inner`], so every explanation is sanitized — control
/// characters removed, invisible and bidirectional characters stripped, and
/// credential shapes redacted — before it can be displayed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApprovalWhy {
    /// Optional one-line explanation; `None` by default.
    why: Option<String>,
}

impl ApprovalWhy {
    /// No explanation.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Build a sanitized one-line explanation. Blank input becomes `None`.
    #[must_use]
    pub fn new(reason: impl AsRef<str>) -> Self {
        let text = sanitize_line(reason.as_ref(), MAX_WHY_CHARS);
        Self {
            why: (!text.is_empty()).then_some(text),
        }
    }

    /// Build the prompt's "why am I being asked" line.
    ///
    /// `covered` pairs already-covered descriptions with their scope labels;
    /// `pending` names the uncovered remainder. `near_rule` is the nearest saved
    /// rule that did not match, shown only when it has a known, non-secret
    /// display shape.
    #[must_use]
    pub fn for_prompt(
        layer: ApprovalLayer,
        pending: &str,
        covered: &[(String, String)],
        near_rule: Option<&str>,
        chained: bool,
    ) -> Self {
        let mut parts = vec![layer.description().to_owned()];
        if !covered.is_empty() {
            let labelled = covered
                .iter()
                .map(|(text, scope)| {
                    format!(
                        "{} ({})",
                        sanitize_line(text, 120),
                        sanitize_line(scope, 40)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            let pending = sanitize_line(pending, 160);
            parts.push(format!(
                "Saved choices already cover {labelled}; {pending} still needs a decision."
            ));
        }
        if let Some(rule) = near_rule.and_then(displayable_rule) {
            parts.push(if chained {
                format!("The nearest saved rule does not cover the whole command: `{rule}`.")
            } else {
                format!("The nearest saved rule does not match: `{rule}`.")
            });
        }
        Self::new(parts.join(" "))
    }

    /// The explanation, when present.
    #[must_use]
    pub fn as_deref(&self) -> Option<&str> {
        self.why.as_deref()
    }

    /// Consume the value and return the explanation.
    #[must_use]
    pub fn into_inner(self) -> Option<String> {
        self.why
    }

    /// Whether no explanation is present.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.why.is_none()
    }
}

/// The saved command rule closest to a command, among rules the prompt may
/// safely display.
///
/// Only rules for the same program qualify, and only a bounded prefix of the
/// command and each rule is compared. The match order is: most leading words in
/// common, then the bounded similarity score, then spelling for a stable tie.
#[must_use]
pub fn nearest_saved_rule(command: &str, entries: &[String]) -> Option<String> {
    let command = bounded_head(command, MAX_SIMILARITY_CHARS);
    let command = command.trim();
    let cmd_program = program(command)?;
    let mut best: Option<(usize, u32, String)> = None;
    for entry in entries.iter().take(MAX_RULES_CONSIDERED) {
        let head = bounded_head(entry, MAX_RULE_KEY_CHARS.saturating_add(1));
        if head.chars().count() > MAX_RULE_KEY_CHARS {
            continue;
        }
        let rule = head.trim();
        if rule.is_empty() {
            continue;
        }
        if program(rule) != Some(cmd_program) || displayable_rule(rule).is_none() {
            continue;
        }
        let candidate = (
            shared_lead(command, rule),
            bounded_similarity(command, rule),
            rule.to_owned(),
        );
        let replace = best.as_ref().is_none_or(|current| {
            candidate.0 > current.0
                || (candidate.0 == current.0 && candidate.1 > current.1)
                || (candidate.0 == current.0 && candidate.1 == current.1 && candidate.2 < current.2)
        });
        if replace {
            best = Some(candidate);
        }
    }
    best.map(|(_, _, rule)| rule)
}

fn bounded_head(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

fn bounded_chars(text: &str, limit: usize) -> Vec<char> {
    text.chars().take(limit).collect()
}

fn program(command: &str) -> Option<&str> {
    for word in command.split_whitespace().take(64) {
        if let Some((name, _)) = word.split_once('=')
            && !word.starts_with('-')
            && !word.starts_with('/')
            && !word.starts_with('.')
            && is_identifier(name)
        {
            continue;
        }
        return word.rsplit('/').next().filter(|part| !part.is_empty());
    }
    None
}

fn is_identifier(text: &str) -> bool {
    let mut characters = text.chars();
    characters
        .next()
        .is_some_and(|character| character.is_ascii_alphabetic() || character == '_')
        && characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
}

fn shared_lead(command: &str, rule: &str) -> usize {
    command
        .split_whitespace()
        .zip(rule.split_whitespace())
        .take_while(|(have, want)| fnmatch_case(have, want))
        .count()
}

fn displayable_rule(rule: &str) -> Option<String> {
    if displayable_git_rule(rule) {
        return Some(rule.to_owned());
    }
    displayable_chmod_rule(rule)
}

fn displayable_git_rule(rule: &str) -> bool {
    let mut words = rule.split_whitespace();
    let (Some("git"), Some(subcommand), None) = (words.next(), words.next(), words.next()) else {
        return false;
    };
    matches!(
        subcommand,
        "status"
            | "diff"
            | "log"
            | "fetch"
            | "push"
            | "pull"
            | "add"
            | "commit"
            | "show"
            | "branch"
            | "checkout"
    )
}

fn displayable_chmod_rule(rule: &str) -> Option<String> {
    let mut words = rule.split_whitespace();
    let (Some("chmod"), Some(mode), Some(target), None) =
        (words.next(), words.next(), words.next(), words.next())
    else {
        return None;
    };
    if !(3..=4).contains(&mode.len()) || !mode.bytes().all(|byte| matches!(byte, b'0'..=b'7')) {
        return None;
    }
    if target.is_empty()
        || !target.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'*' | b'?' | b'/' | b'-')
        })
    {
        return None;
    }
    Some(format!("chmod {mode} ..."))
}

fn bounded_similarity(left: &str, right: &str) -> u32 {
    let mut left = grams(&bounded_chars(left, MAX_SIMILARITY_CHARS));
    let mut right = grams(&bounded_chars(right, MAX_SIMILARITY_CHARS));
    if left.is_empty() || right.is_empty() {
        return 0;
    }
    let total = left.len() + right.len();
    left.sort_unstable();
    right.sort_unstable();
    let mut left_index = 0;
    let mut right_index = 0;
    let mut overlap = 0_usize;
    while left_index < left.len() && right_index < right.len() {
        match left[left_index].cmp(&right[right_index]) {
            Ordering::Less => left_index += 1,
            Ordering::Greater => right_index += 1,
            Ordering::Equal => {
                overlap += 1;
                left_index += 1;
                right_index += 1;
            }
        }
    }
    let score = (2 * overlap * 1_000_000) / total;
    u32::try_from(score).unwrap_or(u32::MAX)
}

fn grams(characters: &[char]) -> Vec<(char, char)> {
    if characters.len() < 2 {
        characters
            .iter()
            .map(|character| (*character, '\0'))
            .collect()
    } else {
        characters
            .windows(2)
            .map(|window| (window[0], window[1]))
            .collect()
    }
}

/// Approval policy read result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalPolicyRead {
    /// The policy was read successfully.
    Read(ApprovalPolicy),
    /// The policy could not be read; saving must fail closed.
    FailedConfigRead(FailedConfigRead),
}

impl ApprovalPolicyRead {
    /// A successfully read policy.
    #[must_use]
    pub fn read(policy: ApprovalPolicy) -> Self {
        Self::Read(policy)
    }

    /// An unreadable policy.
    #[must_use]
    pub fn failed(error: FailedConfigRead) -> Self {
        Self::FailedConfigRead(error)
    }

    /// Whether reading the policy failed.
    #[must_use]
    pub fn is_failed(&self) -> bool {
        matches!(self, Self::FailedConfigRead(_))
    }
}

impl Default for ApprovalPolicyRead {
    fn default() -> Self {
        Self::Read(ApprovalPolicy::default())
    }
}

impl From<ApprovalPolicy> for ApprovalPolicyRead {
    fn from(policy: ApprovalPolicy) -> Self {
        Self::Read(policy)
    }
}

/// Approval policy fields that decide who may answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApprovalPolicy {
    /// Whether only the listed approvers may answer.
    pub approvers_only: bool,
    /// Approver identifiers; `"*"` means any approver.
    pub approvers: Option<Vec<String>>,
}

/// The authority the expired request carried.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApprovalAuthority {
    /// Whether only the listed approvers could answer the request.
    pub approvers_only: bool,
    /// Approver identifiers; `"*"` means any approver.
    pub approvers: Option<Vec<String>>,
}

/// The rule an expired prompt proposed for a future request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpiredRuleProposal {
    /// Detector descriptions or narrow command patterns to save.
    pub pattern_keys: Vec<String>,
    /// Whether the expired prompt offered a permanent answer.
    pub allow_permanent: bool,
    /// Who could have answered the expired request.
    pub authority: ApprovalAuthority,
}

/// Save an expired prompt's proposal as a rule for next time.
///
/// The function never runs the expired action. It refuses with
/// [`SaveOutcome::NotSaved`] before touching disk when:
///
/// - the approval policy could not be read ([`ApprovalPolicyRead::FailedConfigRead`]);
/// - the expired prompt did not offer a permanent answer;
/// - the request's authority, or the current policy, does not permit this
///   caller to save;
/// - the proposal carries more entries than the accepted bound;
/// - any proposed entry is invalid or unsafe.
///
/// Valid entries are deduplicated, merged into the persisted allowlist, and
/// verified by re-reading the file. A failed write or verification is rolled
/// back to the exact prior allowlist state.
#[must_use]
pub fn save_rule_from_expired_prompt(
    store: &AllowlistFileStore,
    approval_policy: &ApprovalPolicyRead,
    proposal: &ExpiredRuleProposal,
    actor_id: Option<&str>,
) -> SaveOutcome {
    let policy = match approval_policy {
        ApprovalPolicyRead::Read(policy) => policy,
        ApprovalPolicyRead::FailedConfigRead(error) => {
            return SaveOutcome::not_saved(format!(
                "The approval policy could not be read, so the rule was not saved: {error}"
            ));
        }
    };
    if !proposal.allow_permanent {
        return SaveOutcome::not_saved(
            "The expired request did not offer a permanent rule, so nothing was saved.",
        );
    }
    if !authority_allows_any(&proposal.authority, policy, actor_id) {
        return SaveOutcome::not_saved(
            "The request's approval authority does not permit saving this rule.",
        );
    }
    if proposal.pattern_keys.len() > MAX_RULE_KEYS {
        return SaveOutcome::not_saved(
            "The proposed rule had too many entries, so nothing was saved.",
        );
    }
    let mut keys = Vec::new();
    let mut seen = BTreeSet::new();
    for key in &proposal.pattern_keys {
        if validate_rule_pattern(key).is_err() {
            return SaveOutcome::not_saved(
                "The proposed rule is invalid or unsafe, so nothing was saved.",
            );
        }
        let key = key.trim();
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
        }
    }
    if keys.is_empty() {
        return SaveOutcome::not_saved(
            "The proposed rule had no usable entries, so nothing was saved.",
        );
    }
    match store.save_allowlist(&keys, true) {
        SaveOutcome::Saved { pattern_keys, .. } => {
            let count = pattern_keys.len();
            let noun = if count == 1 { "entry" } else { "entries" };
            SaveOutcome::saved(
                pattern_keys,
                format!("Saved {count} rule {noun} for next time."),
            )
        }
        SaveOutcome::AlreadyCovered { pattern_keys, .. } => SaveOutcome::already_covered(
            pattern_keys,
            "The rule is already covered by the saved allowlist.",
        ),
        SaveOutcome::NotSaved { notice } => SaveOutcome::not_saved(notice),
    }
}

fn authority_allows(policy: &ApprovalPolicy, actor_id: Option<&str>) -> bool {
    if policy.approvers_only && actor_id.is_none() {
        return false;
    }
    match policy.approvers.as_deref() {
        None => true,
        Some(approvers) => approvers
            .iter()
            .any(|approver| approver == "*" || actor_id.is_some_and(|actor| approver == actor)),
    }
}

fn authority_allows_authority(authority: &ApprovalAuthority, actor_id: Option<&str>) -> bool {
    if authority.approvers_only && actor_id.is_none() {
        return false;
    }
    match authority.approvers.as_deref() {
        None => true,
        Some(approvers) => approvers
            .iter()
            .any(|approver| approver == "*" || actor_id.is_some_and(|actor| approver == actor)),
    }
}

fn authority_allows_any(
    authority: &ApprovalAuthority,
    policy: &ApprovalPolicy,
    actor_id: Option<&str>,
) -> bool {
    authority_allows_authority(authority, actor_id) && authority_allows(policy, actor_id)
}

/// The allowlist root or file name was unusable.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StoreError {
    /// The file name was not one normal component.
    #[error("invalid allowlist file name: {0}")]
    InvalidFileName(String),
    /// The root could not be opened as a directory.
    #[error("allowlist root is not usable: {0}")]
    InvalidRoot(String),
}

/// Transactional persistence for the `command_allowlist` key.
///
/// The store pins its root directory, refuses a symlinked target, writes a
/// temporary sibling with mode `0600` on Unix, renames it into place, and
/// verifies a required write by reading the file back through the same pinned
/// descriptor. The whole read-merge-write-verify-rollback window holds a
/// process-wide lock keyed by the canonical configuration path, so concurrent
/// saves on the same file, even through separate handles, serialize instead of
/// interleaving or clobbering one another.
pub struct AllowlistFileStore {
    policy: PathPolicy,
    file_name: String,
}

/// A per-file save lock handed out by [`SAVE_LOCKS`].
type SaveLock = Arc<Mutex<()>>;

/// Process-wide save locks, one per canonical configuration file path.
///
/// Independent [`AllowlistFileStore`] handles that point at the same file share
/// one lock, so their read-merge-write-verify-rollback windows cannot
/// interleave. A poisoned lock is recovered rather than propagated: one
/// panicked saver must not disable saving for the rest of the process.
static SAVE_LOCKS: OnceLock<Mutex<HashMap<PathBuf, SaveLock>>> = OnceLock::new();

/// Fetch the process-wide save lock for `path`.
///
/// The caller locks the returned [`SaveLock`] and holds the guard for its
/// whole save window.
fn save_lock_for(path: PathBuf) -> SaveLock {
    let registry = SAVE_LOCKS.get_or_init(Mutex::default);
    let mut registry = registry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    registry.entry(path).or_default().clone()
}

impl AllowlistFileStore {
    /// Create a store for `file_name` directly beneath `root`.
    ///
    /// `root` must already exist. `file_name` must be one normal component, so
    /// the configuration cannot escape the root.
    pub fn new(root: impl AsRef<Path>, file_name: impl Into<String>) -> Result<Self, StoreError> {
        let file_name = file_name.into();
        validate_file_name(&file_name)?;
        let root: &Path = root.as_ref();
        let policy =
            PathPolicy::new(root).map_err(|error| StoreError::InvalidRoot(error.to_string()))?;
        Ok(Self { policy, file_name })
    }

    /// Create a store rooted at the path's parent directory.
    pub fn at_path(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path = path.as_ref();
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| StoreError::InvalidFileName("path has no UTF-8 file name".to_owned()))?;
        let root = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Self::new(root, file_name)
    }

    /// The pinned root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        self.policy.root()
    }

    /// The validated file name within the root.
    #[must_use]
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// The resolved path of the managed configuration file.
    #[must_use]
    pub fn path(&self) -> PathBuf {
        self.policy.root().join(&self.file_name)
    }

    /// Read the configuration document, treating a missing file as empty.
    pub fn read(&self) -> Result<AllowlistConfig, FailedConfigRead> {
        match self.read_bytes()? {
            Some(bytes) => {
                let raw = std::str::from_utf8(&bytes).map_err(|error| {
                    FailedConfigRead::new(format!("configuration is not valid UTF-8: {error}"))
                })?;
                AllowlistConfig::from_json(raw)
            }
            None => Ok(AllowlistConfig::default()),
        }
    }

    /// Read only the exact prior `command_allowlist` state.
    #[must_use]
    pub fn prior_allowlist(&self) -> PriorAllowlistState {
        match self.read() {
            Ok(config) => config.command_allowlist(),
            Err(error) => PriorAllowlistState::FailedConfigRead(error),
        }
    }

    /// Save `patterns`, optionally requiring a verified read-back.
    ///
    /// With `require_written`, the outcome is [`SaveOutcome::Saved`] only after
    /// the file re-read holds every requested entry. A write error, read error,
    /// malformed re-read, or missing entry restores the exact prior
    /// `command_allowlist` state and returns [`SaveOutcome::NotSaved`].
    #[must_use]
    pub fn save_allowlist(&self, patterns: &[String], require_written: bool) -> SaveOutcome {
        self.save_allowlist_with_verifier(patterns, require_written, |_, expected| {
            let persisted = self.read()?;
            verify_persisted(&persisted, expected)
        })
    }

    /// Save rule entries with a required, verified read-back.
    #[must_use]
    pub fn save_rule(&self, pattern_keys: &[String]) -> SaveOutcome {
        self.save_allowlist(pattern_keys, true)
    }

    fn save_allowlist_with_verifier<F>(
        &self,
        patterns: &[String],
        require_written: bool,
        verify: F,
    ) -> SaveOutcome
    where
        F: FnOnce(&AllowlistConfig, &BTreeSet<String>) -> Result<(), FailedConfigRead>,
    {
        if patterns.len() > MAX_RULE_KEYS {
            return SaveOutcome::not_saved(
                "The proposed rule had too many entries, so nothing was saved.",
            );
        }
        let mut normalized = BTreeSet::new();
        for pattern in patterns {
            if validate_rule_pattern(pattern).is_err() {
                return SaveOutcome::not_saved(
                    "The proposed rule is invalid or unsafe, so nothing was saved.",
                );
            }
            normalized.insert(pattern.trim().to_owned());
        }
        if normalized.is_empty() {
            return SaveOutcome::not_saved("There was no rule to save.");
        }

        // Serialize the whole read-merge-write-verify-rollback window per
        // canonical path, across every handle that points at this file, so a
        // concurrent save cannot interleave with or clobber this one and its
        // rollback still sees the exact prior key state.
        let save_lock = save_lock_for(self.path());
        let _save_guard = save_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let original = match self.read() {
            Ok(config) => config,
            Err(error) => {
                return SaveOutcome::not_saved(format!(
                    "The allowlist could not be read, so nothing was saved: {error}"
                ));
            }
        };
        let prior = original.command_allowlist();
        let existing = match &prior {
            PriorAllowlistState::Absent(_) => BTreeSet::new(),
            PriorAllowlistState::Present(entries) => {
                entries.iter().cloned().collect::<BTreeSet<_>>()
            }
            PriorAllowlistState::FailedConfigRead(error) => {
                return SaveOutcome::not_saved(format!(
                    "The allowlist could not be read, so nothing was saved: {error}"
                ));
            }
        };
        if normalized.is_subset(&existing) {
            return SaveOutcome::already_covered(
                normalized.into_iter().collect(),
                "The rule is already in the saved allowlist.",
            );
        }

        let merged = existing.union(&normalized).cloned().collect::<Vec<_>>();
        let mut updated = original.clone();
        updated.set_command_allowlist(&merged);
        if let Err(error) = self.write_config(&updated) {
            self.rollback(&original, &prior);
            return SaveOutcome::not_saved(format!(
                "The rule could not be written, so nothing was saved: {error}"
            ));
        }
        if !require_written {
            return SaveOutcome::saved(
                normalized.into_iter().collect(),
                "The rule was saved to the allowlist.",
            );
        }
        match verify(&updated, &normalized) {
            Ok(()) => SaveOutcome::saved(
                normalized.into_iter().collect(),
                "The rule was saved and verified on disk.",
            ),
            Err(error) => {
                self.rollback(&original, &prior);
                SaveOutcome::not_saved(format!(
                    "The saved rule could not be verified, so the allowlist was rolled back: {error}"
                ))
            }
        }
    }

    fn write_config(&self, config: &AllowlistConfig) -> Result<(), FailedConfigRead> {
        let raw = config.to_json_string()?;
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(FailedConfigRead::new(
                "configuration is larger than the supported limit",
            ));
        }
        self.write_bytes(raw.as_bytes())
    }

    fn rollback(&self, original: &AllowlistConfig, prior: &PriorAllowlistState) {
        let mut restored = original.clone();
        restored.restore_prior(prior);
        if let Err(error) = self.write_config(&restored) {
            tracing::warn!(%error, "could not roll back an unverified allowlist write");
        }
    }

    #[cfg(unix)]
    fn read_bytes(&self) -> Result<Option<Vec<u8>>, FailedConfigRead> {
        let (directory, _) = self.policy.open_dir(Path::new(".")).map_err(|error| {
            FailedConfigRead::new(format!("allowlist directory could not be opened: {error}"))
        })?;
        let opened =
            PathPolicy::open_regular_read_in_dir(&directory, &self.file_name).map_err(|error| {
                FailedConfigRead::new(format!("allowlist config could not be opened: {error}"))
            })?;
        let Some(mut file) = opened else {
            return Ok(None);
        };
        let limit = u64::try_from(MAX_CONFIG_BYTES)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let mut bytes = Vec::new();
        file.by_ref()
            .take(limit)
            .read_to_end(&mut bytes)
            .map_err(|error| {
                FailedConfigRead::new(format!("allowlist config could not be read: {error}"))
            })?;
        if bytes.len() > MAX_CONFIG_BYTES {
            return Err(FailedConfigRead::new(
                "allowlist config is larger than the supported limit",
            ));
        }
        Ok(Some(bytes))
    }

    #[cfg(not(unix))]
    fn read_bytes(&self) -> Result<Option<Vec<u8>>, FailedConfigRead> {
        let path = self.path();
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(FailedConfigRead::new(
                    "allowlist config path is a symbolic link",
                ));
            }
            Ok(metadata) if !metadata.is_file() => {
                return Err(FailedConfigRead::new(
                    "allowlist config path is not a regular file",
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(FailedConfigRead::new(format!(
                    "allowlist config could not be inspected: {error}"
                )));
            }
        }
        let mut file = std::fs::File::open(&path).map_err(|error| {
            FailedConfigRead::new(format!("allowlist config could not be opened: {error}"))
        })?;
        let limit = u64::try_from(MAX_CONFIG_BYTES)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let mut bytes = Vec::new();
        file.by_ref()
            .take(limit)
            .read_to_end(&mut bytes)
            .map_err(|error| {
                FailedConfigRead::new(format!("allowlist config could not be read: {error}"))
            })?;
        if bytes.len() > MAX_CONFIG_BYTES {
            return Err(FailedConfigRead::new(
                "allowlist config is larger than the supported limit",
            ));
        }
        Ok(Some(bytes))
    }

    #[cfg(unix)]
    fn write_bytes(&self, bytes: &[u8]) -> Result<(), FailedConfigRead> {
        let (directory, _) = self.policy.open_dir(Path::new(".")).map_err(|error| {
            FailedConfigRead::new(format!("allowlist directory could not be opened: {error}"))
        })?;
        if let Ok(metadata) = std::fs::symlink_metadata(self.path())
            && metadata.file_type().is_symlink()
        {
            return Err(FailedConfigRead::new(
                "allowlist config path is a symbolic link",
            ));
        }
        PathPolicy::write_atomic_in_dir(&directory, &self.file_name, bytes).map_err(|error| {
            FailedConfigRead::new(format!("allowlist config could not be written: {error}"))
        })
    }

    #[cfg(not(unix))]
    fn write_bytes(&self, bytes: &[u8]) -> Result<(), FailedConfigRead> {
        if let Ok(metadata) = std::fs::symlink_metadata(self.path())
            && metadata.file_type().is_symlink()
        {
            return Err(FailedConfigRead::new(
                "allowlist config path is a symbolic link",
            ));
        }
        self.policy
            .write_atomic(Path::new(&self.file_name), bytes, false)
            .map_err(|error| {
                FailedConfigRead::new(format!("allowlist config could not be written: {error}"))
            })
    }
}

fn validate_file_name(file_name: &str) -> Result<(), StoreError> {
    if file_name.is_empty()
        || file_name == "."
        || file_name == ".."
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains('\0')
    {
        return Err(StoreError::InvalidFileName(file_name.to_owned()));
    }
    Ok(())
}

fn verify_persisted(
    config: &AllowlistConfig,
    expected: &BTreeSet<String>,
) -> Result<(), FailedConfigRead> {
    match config.command_allowlist() {
        PriorAllowlistState::Present(entries) => {
            let present = entries.iter().map(String::as_str).collect::<BTreeSet<_>>();
            let complete = expected
                .iter()
                .all(|rule| present.contains(rule.as_str()) && validate_rule_pattern(rule).is_ok());
            if complete {
                Ok(())
            } else {
                Err(FailedConfigRead::new(
                    "the saved rule is absent from the re-read allowlist",
                ))
            }
        }
        PriorAllowlistState::Absent(_) => Err(FailedConfigRead::new(
            "the re-read allowlist has no command_allowlist key",
        )),
        PriorAllowlistState::FailedConfigRead(error) => Err(error),
    }
}

/// Redact, strip invisible and bidirectional characters, redact again, and
/// bound the result.
///
/// The input is bounded before the first redaction so a large line cannot make
/// the redaction work unbounded. The second redaction runs after the stripping,
/// so a credential that was split by an invisible or bidirectional character
/// and reassembled by the stripping cannot reach a user-facing line unredacted.
fn sanitize_line(text: &str, max_chars: usize) -> String {
    let bounded = bounded_head(text, max_chars.saturating_mul(4));
    let redacted = Redactor::redact_text(&bounded, None);
    let normalized = normalize_visible_line(&redacted, max_chars.saturating_mul(4));
    let redacted_twice = Redactor::redact_text(&normalized, None);
    normalize_visible_line(&redacted_twice, max_chars)
}

/// Whether `character` can hide or reorder text: Unicode format (`Cf`)
/// characters, bidirectional controls, and tag characters.
///
/// A credential split by one of these characters reassembles once the
/// character is removed, so [`sanitize_line`] strips them and redacts a
/// second time before the line is shown.
fn is_invisible_or_bidi(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{E0000}'..='\u{E007F}'
    )
}

/// Strip invisible and bidirectional characters, collapse every run of control
/// or whitespace characters into a single space, and keep at most `max_chars`
/// characters.
fn normalize_visible_line(text: &str, max_chars: usize) -> String {
    let mut normalized = String::with_capacity(text.len().min(max_chars));
    let mut used = 0_usize;
    let mut last_space = false;
    for character in text.chars() {
        if used >= max_chars {
            break;
        }
        if is_invisible_or_bidi(character) {
            continue;
        }
        let shown = if character.is_control() || character.is_whitespace() {
            ' '
        } else {
            character
        };
        if shown == ' ' {
            if !last_space && !normalized.is_empty() {
                normalized.push(' ');
                used += 1;
            }
            last_space = true;
        } else {
            normalized.push(shown);
            used += 1;
            last_space = false;
        }
    }
    normalized.trim().to_owned()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    fn proposal(keys: &[&str]) -> ExpiredRuleProposal {
        ExpiredRuleProposal {
            pattern_keys: keys.iter().map(|key| (*key).to_owned()).collect(),
            allow_permanent: true,
            authority: ApprovalAuthority {
                approvers_only: false,
                approvers: Some(vec!["*".to_owned()]),
            },
        }
    }

    fn store(directory: &tempfile::TempDir) -> AllowlistFileStore {
        AllowlistFileStore::new(directory.path(), "config.json").unwrap()
    }

    fn read_json(store: &AllowlistFileStore) -> serde_json::Value {
        serde_json::from_str(&fs::read_to_string(store.path()).unwrap()).unwrap()
    }

    #[test]
    fn saving_a_rule_from_an_expired_prompt_persists_on_read_back() {
        let directory = tempdir().unwrap();
        fs::write(directory.path().join("config.json"), r#"{"keep":"value"}"#).unwrap();
        let store = store(&directory);
        let outcome = save_rule_from_expired_prompt(
            &store,
            &ApprovalPolicyRead::default(),
            &proposal(&["recursive delete", "recursive delete"]),
            None,
        );

        assert_eq!(outcome.status(), SaveStatus::Saved);
        assert_eq!(outcome.pattern_keys(), &["recursive delete".to_owned()][..]);
        let config = store.read().unwrap();
        assert_eq!(
            config.command_allowlist(),
            PriorAllowlistState::Present(vec!["recursive delete".to_owned()])
        );
        let persisted = read_json(&store);
        assert_eq!(persisted["keep"], json!("value"));
        assert_eq!(persisted["command_allowlist"], json!(["recursive delete"]));

        let repeated = save_rule_from_expired_prompt(
            &store,
            &ApprovalPolicyRead::default(),
            &proposal(&["recursive delete"]),
            None,
        );
        assert_eq!(repeated.status(), SaveStatus::AlreadyCovered);
        let persisted = read_json(&store);
        assert_eq!(
            persisted["command_allowlist"],
            json!(["recursive delete"]),
            "the repeated save must not duplicate the entry"
        );
    }

    #[test]
    fn merging_existing_entries_deduplicates_cleanly() {
        let directory = tempdir().unwrap();
        fs::write(
            directory.path().join("config.json"),
            r#"{"command_allowlist":["keep","keep","recursive delete"]}"#,
        )
        .unwrap();
        let store = store(&directory);
        let outcome = store.save_rule(&[
            "recursive delete".to_owned(),
            "new rule".to_owned(),
            "new rule".to_owned(),
        ]);
        assert_eq!(outcome.status(), SaveStatus::Saved);
        let persisted = read_json(&store);
        assert_eq!(
            persisted["command_allowlist"],
            json!(["keep", "new rule", "recursive delete"])
        );
    }

    #[test]
    fn read_back_failure_rolls_back_the_prior_present_allowlist() {
        let directory = tempdir().unwrap();
        fs::write(
            directory.path().join("config.json"),
            r#"{"command_allowlist":["keep me"],"other":42}"#,
        )
        .unwrap();
        let store = store(&directory);
        let outcome = store.save_allowlist_with_verifier(&["new rule".to_owned()], true, |_, _| {
            Err(FailedConfigRead::new("injected read-back failure"))
        });

        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert!(outcome.notice().contains("rolled back"));
        let config = store.read().unwrap();
        assert_eq!(
            config.command_allowlist(),
            PriorAllowlistState::Present(vec!["keep me".to_owned()])
        );
        let persisted = read_json(&store);
        assert_eq!(persisted["other"], json!(42));
    }

    #[test]
    fn read_back_failure_restores_an_absent_allowlist_key() {
        let directory = tempdir().unwrap();
        fs::write(directory.path().join("config.json"), r#"{"other":42}"#).unwrap();
        let store = store(&directory);
        let outcome =
            store.save_allowlist_with_verifier(&["recursive delete".to_owned()], true, |_, _| {
                Err(FailedConfigRead::new("injected read-back failure"))
            });

        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert!(
            store.read().unwrap().command_allowlist().is_absent(),
            "the rollback must restore key absence, not write an empty list"
        );
        let persisted = read_json(&store);
        assert!(persisted.get("command_allowlist").is_none());
        assert_eq!(persisted["other"], json!(42));
    }

    #[test]
    fn unreadable_approval_policy_fails_closed_without_mutating_disk() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("config.json");
        fs::write(&path, r#"{"command_allowlist":["keep me"]}"#).unwrap();
        let store = store(&directory);
        let before = fs::read(&path).unwrap();

        let outcome = save_rule_from_expired_prompt(
            &store,
            &ApprovalPolicyRead::failed(FailedConfigRead::new("config unreadable")),
            &proposal(&["recursive delete"]),
            None,
        );

        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert_eq!(fs::read(&path).unwrap(), before);
        assert_eq!(
            store.read().unwrap().command_allowlist(),
            PriorAllowlistState::Present(vec!["keep me".to_owned()])
        );
    }

    #[test]
    fn narrowed_authority_refuses_an_unidentified_save() {
        let directory = tempdir().unwrap();
        let store = store(&directory);
        let mut expanded = proposal(&["recursive delete"]);
        expanded.authority = ApprovalAuthority {
            approvers_only: true,
            approvers: Some(vec!["alice".to_owned()]),
        };

        let outcome =
            save_rule_from_expired_prompt(&store, &ApprovalPolicyRead::default(), &expanded, None);

        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert!(store.read().unwrap().command_allowlist().is_absent());
    }

    #[test]
    fn prior_state_distinguishes_absent_present_empty_and_unreadable() {
        let absent = AllowlistConfig::from_json("{}")
            .unwrap()
            .command_allowlist();
        assert!(matches!(
            absent,
            PriorAllowlistState::Absent(AbsentSentinel)
        ));

        let empty = AllowlistConfig::from_json(r#"{"command_allowlist":[]}"#)
            .unwrap()
            .command_allowlist();
        assert!(matches!(
            empty,
            PriorAllowlistState::Present(entries) if entries.is_empty()
        ));

        let unreadable = AllowlistConfig::from_json(r#"{"command_allowlist":[1]}"#)
            .unwrap()
            .command_allowlist();
        assert!(matches!(
            unreadable,
            PriorAllowlistState::FailedConfigRead(_)
        ));
        assert!(AllowlistConfig::from_json("not json").is_err());
    }

    #[test]
    fn absent_sentinel_survives_clone_and_rollback() {
        let prior = PriorAllowlistState::Absent(ABSENT);
        let cloned = prior.clone();
        assert!(matches!(
            cloned,
            PriorAllowlistState::Absent(AbsentSentinel)
        ));

        let mut config = AllowlistConfig::default();
        config.set_command_allowlist(&["temporary".to_owned()]);
        config.restore_prior(&cloned);
        assert!(config.command_allowlist().is_absent());
    }

    #[test]
    fn read_back_verification_rejects_a_missing_entry() {
        let config = AllowlistConfig::from_json(r#"{"command_allowlist":["other"]}"#).unwrap();
        let expected = BTreeSet::from(["recursive delete".to_owned()]);
        assert!(verify_persisted(&config, &expected).is_err());
    }

    #[test]
    fn why_defaults_to_none_and_sanitizes_redacts_and_bounds_text() {
        let default = ApprovalWhy::default();
        assert!(default.is_none());
        assert_eq!(default.as_deref(), None);
        assert_eq!(ApprovalWhy::none().into_inner(), None);

        let shaped = ["s", "k-", "abcdefghijklmnopqrstuvwxyz0123456789"].concat();
        let why = ApprovalWhy::new(format!("first line\nsecond line {shaped}"));
        let text = why.as_deref().unwrap();
        assert!(!text.contains('\n'));
        assert!(!text.contains(["s", "k-"].concat().as_str()));
        assert!(text.chars().count() <= MAX_WHY_CHARS);

        let long = ApprovalWhy::new("a".repeat(MAX_WHY_CHARS * 10));
        assert_eq!(long.as_deref().unwrap().chars().count(), MAX_WHY_CHARS);
        assert!(ApprovalWhy::new(" \n\t ").is_none());
    }

    #[test]
    fn prompt_reason_includes_policy_and_a_displayable_nearest_rule() {
        let why = ApprovalWhy::for_prompt(
            ApprovalLayer::Manual,
            "git push",
            &[("git status".to_owned(), "permanent".to_owned())],
            Some("git status"),
            false,
        );
        let text = why.as_deref().unwrap();
        assert!(text.contains("manual approval policy"));
        assert!(text.contains("git status"));
        assert!(!text.contains(["s", "k-"].concat().as_str()));
    }

    #[test]
    fn similarity_compares_only_a_bounded_head() {
        let prefix = "a".repeat(MAX_SIMILARITY_CHARS);
        let left = format!("{prefix}left-tail");
        let right = format!("{prefix}right-tail");
        assert_eq!(bounded_similarity(&left, &right), 1_000_000);

        let huge = "z".repeat(1_000_000);
        assert_eq!(bounded_similarity(&huge, &huge), 1_000_000);
        assert_eq!(bounded_similarity(&huge, ""), 0);
    }

    #[test]
    fn nearest_saved_rule_uses_only_displayable_same_program_rules() {
        let entries = vec![
            "git status".to_owned(),
            "git diff".to_owned(),
            "chmod 755 script.sh".to_owned(),
            "curl https://example.invalid/secret".to_owned(),
        ];
        assert_eq!(
            nearest_saved_rule("git status --short", &entries).as_deref(),
            Some("git status")
        );
        assert_eq!(
            nearest_saved_rule("chmod 755 deploy.sh", &entries).as_deref(),
            Some("chmod 755 script.sh")
        );
        assert_eq!(
            nearest_saved_rule("curl https://example.invalid/other", &entries),
            None
        );
        let huge = "x".repeat(1_000_000);
        assert_eq!(nearest_saved_rule(&huge, &entries), None);
    }

    #[test]
    fn rule_validation_rejects_unsafe_and_unbounded_patterns() {
        assert_eq!(validate_rule_pattern(""), Err(RuleValidationError::Empty));
        assert_eq!(
            validate_rule_pattern("*"),
            Err(RuleValidationError::UnrestrictedWildcard)
        );
        assert_eq!(
            validate_rule_pattern("rm -rf; reboot"),
            Err(RuleValidationError::UnsafeSyntax)
        );
        assert_eq!(
            validate_rule_pattern(&"a".repeat(MAX_RULE_KEY_CHARS + 1)),
            Err(RuleValidationError::TooLong)
        );
        assert!(validate_rule_pattern("git status").is_ok());
        assert!(validate_rule_pattern("recursive delete").is_ok());
    }

    #[test]
    fn rule_validation_rejects_invisible_and_bidi_characters() {
        let patterns = [
            "git push\u{200B}".to_owned(),
            "\u{202E}git push".to_owned(),
            "git\u{00AD}status".to_owned(),
            "git\u{034F}status".to_owned(),
            "git\u{061C}status".to_owned(),
            "git\u{180E}status".to_owned(),
            "git\u{2066}status".to_owned(),
            "git\u{FEFF}status".to_owned(),
            "git\u{E0001}status".to_owned(),
        ];
        for pattern in patterns {
            assert_eq!(
                validate_rule_pattern(&pattern),
                Err(RuleValidationError::InvisibleCharacter),
                "pattern {pattern:?} must be rejected"
            );
        }
    }

    #[test]
    fn whitespace_separated_wildcard_patterns_are_rejected_as_unrestricted() {
        for pattern in ["* *", "* ?", "? *", "*   *", "?  ?", " [ ] ", "*\u{00A0}*"] {
            assert_eq!(
                validate_rule_pattern(pattern),
                Err(RuleValidationError::UnrestrictedWildcard),
                "pattern {pattern:?} must be rejected"
            );
        }
        // Wildcards anchored to a real word remain narrow, valid rules.
        assert!(validate_rule_pattern("git *").is_ok());
        assert!(validate_rule_pattern("rm -?f").is_ok());
    }

    #[test]
    fn invalid_rule_proposal_does_not_touch_disk() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("config.json");
        fs::write(&path, r#"{"command_allowlist":["keep me"]}"#).unwrap();
        let store = store(&directory);
        let before = fs::read(&path).unwrap();

        let outcome = save_rule_from_expired_prompt(
            &store,
            &ApprovalPolicyRead::default(),
            &proposal(&["rm -rf; reboot"]),
            None,
        );

        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert_eq!(fs::read(&path).unwrap(), before);
    }

    #[test]
    fn too_many_entries_are_rejected_before_touching_disk() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("config.json");
        fs::write(&path, r#"{"command_allowlist":["keep me"]}"#).unwrap();
        let store = store(&directory);
        let before = fs::read(&path).unwrap();

        let too_many: Vec<String> = (0..=MAX_RULE_KEYS)
            .map(|index| format!("rule {index}"))
            .collect();
        assert_eq!(
            store.save_allowlist(&too_many, true).status(),
            SaveStatus::NotSaved,
            "save_allowlist must enforce the entry bound up front"
        );
        assert_eq!(fs::read(&path).unwrap(), before);

        let references: Vec<&str> = too_many.iter().map(String::as_str).collect();
        let outcome = save_rule_from_expired_prompt(
            &store,
            &ApprovalPolicyRead::default(),
            &proposal(&references),
            None,
        );
        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert_eq!(fs::read(&path).unwrap(), before);

        // The bound itself remains savable in a single save.
        let exact: Vec<String> = (0..MAX_RULE_KEYS)
            .map(|index| format!("rule {index}"))
            .collect();
        assert_eq!(
            store.save_allowlist(&exact, true).status(),
            SaveStatus::Saved
        );
        let expected: BTreeSet<String> = ["keep me".to_owned()]
            .into_iter()
            .chain((0..MAX_RULE_KEYS).map(|index| format!("rule {index}")))
            .collect();
        let saved: BTreeSet<String> = store
            .read()
            .unwrap()
            .command_allowlist()
            .entries()
            .unwrap_or_default()
            .iter()
            .cloned()
            .collect();
        assert_eq!(saved, expected);
    }

    #[test]
    fn an_oversized_serialized_config_is_rejected_without_overwriting_disk() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("config.json");
        // Find a pad length whose compact seed reads under the byte cap while
        // both the merged rewrite and a rollback rewrite of the seed exceed it,
        // so a rejected save cannot touch the file at all.
        let overhead = r#"{"pad":"","command_allowlist":["keep me"]}"#.len();
        let mut pad_len = MAX_CONFIG_BYTES - overhead - 100;
        let seed = loop {
            let pad = "a".repeat(pad_len);
            let seed = format!(r#"{{"pad":"{pad}","command_allowlist":["keep me"]}}"#);
            assert!(
                seed.len() <= MAX_CONFIG_BYTES,
                "the seed must stay under the read bound"
            );
            let mut merged = AllowlistConfig::from_json(&seed).unwrap();
            merged.set_command_allowlist(&["keep me".to_owned(), "one more entry".to_owned()]);
            let mut restored = AllowlistConfig::from_json(&seed).unwrap();
            restored.set_command_allowlist(&["keep me".to_owned()]);
            if merged.to_json_string().unwrap().len() > MAX_CONFIG_BYTES
                && restored.to_json_string().unwrap().len() > MAX_CONFIG_BYTES
            {
                break seed;
            }
            pad_len += 8;
        };
        fs::write(&path, &seed).unwrap();
        let store = store(&directory);
        let before = fs::read(&path).unwrap();

        let outcome = store.save_rule(&["one more entry".to_owned()]);

        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert_eq!(fs::read(&path).unwrap(), before);
        assert_eq!(
            store.read().unwrap(),
            AllowlistConfig::from_json(&seed).unwrap()
        );
    }

    #[test]
    fn concurrent_saves_across_handles_are_serialized_without_losing_entries() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("config.json");
        fs::write(&path, r#"{"command_allowlist":["keep me"]}"#).unwrap();
        let threads = 8;
        let mut handles = Vec::new();
        for index in 0..threads {
            let store = AllowlistFileStore::at_path(&path).unwrap();
            handles.push(std::thread::spawn(move || {
                let entry = format!("concurrent rule {index}");
                assert_eq!(
                    store.save_rule(&[entry]).status(),
                    SaveStatus::Saved,
                    "every serialized save must verify"
                );
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let expected: BTreeSet<String> = ["keep me".to_owned()]
            .into_iter()
            .chain((0..threads).map(|index| format!("concurrent rule {index}")))
            .collect();
        let saved: BTreeSet<String> = AllowlistFileStore::at_path(&path)
            .unwrap()
            .read()
            .unwrap()
            .command_allowlist()
            .entries()
            .unwrap_or_default()
            .iter()
            .cloned()
            .collect();
        assert_eq!(saved, expected);
    }

    #[test]
    fn user_facing_notices_are_sanitized_and_bounded() {
        let secret = ["abcdefghijklmnopqrstuvwxyz", "012345"].concat();
        let scheme = ["bear", "er"].concat();
        let notice = sanitize_line(
            &format!("token={scheme} {secret}\n{}", "x".repeat(10_000)),
            MAX_NOTICE_CHARS,
        );
        assert!(!notice.contains('\n'));
        assert!(!notice.contains(secret.as_str()));
        assert!(notice.chars().count() <= MAX_NOTICE_CHARS);

        let directory = tempdir().unwrap();
        let store = store(&directory);
        let outcome = save_rule_from_expired_prompt(
            &store,
            &ApprovalPolicyRead::failed(FailedConfigRead::new(format!(
                "{scheme} {secret}\nsecond line"
            ))),
            &proposal(&["recursive delete"]),
            None,
        );
        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert!(!outcome.notice().contains('\n'));
        assert!(!outcome.notice().contains(secret.as_str()));
    }

    #[test]
    fn invisible_and_bidi_characters_are_stripped_and_split_credentials_redacted() {
        let zero_width = '\u{200B}';
        let bidi_override = '\u{202E}';

        let why = ApprovalWhy::new(format!("left{zero_width}right{bidi_override}end"));
        assert_eq!(why.as_deref(), Some("leftrightend"));
        assert!(ApprovalWhy::new(format!("{zero_width}{bidi_override}")).is_none());

        // A credential split by an invisible or bidirectional character is
        // shorter than the redaction shape on either side of the split, so the
        // first redaction pass cannot match it; once the separator is stripped
        // the token reassembles and the second pass must redact it.
        let body = "abcdefghijklmnopqrstuvwxyz012345";
        for separator in [zero_width, bidi_override] {
            let split = [
                ["s", "k-"].concat(),
                body[..8].to_owned(),
                separator.to_string(),
                body[8..].to_owned(),
            ]
            .concat();

            let why = ApprovalWhy::new(format!("reason {split} done"));
            let text = why.as_deref().expect("a nonblank reason must survive");
            assert!(
                !text.contains(body),
                "the split credential must be redacted"
            );
            assert!(text.contains("[REDACTED]"));

            let directory = tempdir().unwrap();
            let store = store(&directory);
            let outcome = save_rule_from_expired_prompt(
                &store,
                &ApprovalPolicyRead::failed(FailedConfigRead::new(format!("read failed {split}"))),
                &proposal(&["recursive delete"]),
                None,
            );
            assert_eq!(outcome.status(), SaveStatus::NotSaved);
            assert!(!outcome.notice().contains(body));
            assert!(outcome.notice().contains("[REDACTED]"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn created_allowlist_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let store = store(&directory);
        let outcome = store.save_rule(&["recursive delete".to_owned()]);
        assert_eq!(outcome.status(), SaveStatus::Saved);
        let mode = fs::metadata(store.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_allowlist_path_is_refused_without_mutation() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let real = directory.path().join("real.json");
        fs::write(&real, r#"{"command_allowlist":["keep me"]}"#).unwrap();
        let link = directory.path().join("config.json");
        symlink(&real, &link).unwrap();
        let store = store(&directory);
        let before = fs::read(&real).unwrap();

        assert!(store.read().is_err());
        let outcome = store.save_rule(&["recursive delete".to_owned()]);
        assert_eq!(outcome.status(), SaveStatus::NotSaved);
        assert_eq!(fs::read(&real).unwrap(), before);
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn store_rejects_escaping_file_names() {
        let directory = tempdir().unwrap();
        for name in ["", ".", "..", "../config.json", "nested/config.json"] {
            assert!(
                AllowlistFileStore::new(directory.path(), name).is_err(),
                "file name '{name}' must be rejected"
            );
        }
    }
}
