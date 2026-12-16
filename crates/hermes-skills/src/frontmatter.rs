//! Parsing and rendering of `agentskills.io`-compatible `SKILL.md` documents.
//!
//! A skill document is a `---`-delimited YAML frontmatter block followed by a
//! Markdown body. Parsing computes a SHA-256 digest over the raw document so
//! skill content can be tracked byte-stably across discovery runs (which keeps
//! prompt-cache-visible catalog output deterministic).

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::error::SkillError;

/// Maximum slug length accepted by [`validate_slug`] (`[a-z0-9][a-z0-9_-]{0,63}`).
const MAX_SLUG_LEN: usize = 64;
const MAX_DESCRIPTION_BYTES: usize = 1_024;
const MAX_VERSION_BYTES: usize = 64;
const MAX_AUTHOR_BYTES: usize = 128;

/// Maximum encoded size of one `SKILL.md` document.
pub(crate) const MAX_SKILL_FILE_BYTES: usize = 256 * 1024;
/// Maximum size of the YAML frontmatter block passed to the YAML parser.
pub(crate) const MAX_FRONTMATTER_BYTES: usize = 16 * 1024;
/// Maximum number and encoded sizes of catalog tags.
pub(crate) const MAX_TAGS: usize = 16;
pub(crate) const MAX_TAG_BYTES: usize = 48;
pub(crate) const MAX_TOTAL_TAG_BYTES: usize = 256;
/// Maximum number and encoded size of invocation triggers.
const MAX_TRIGGERS: usize = 32;
const MAX_TRIGGER_BYTES: usize = 128;

fn deserialize_bounded_string<'de, D, const MAX: usize>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedString<const M: usize>;

    impl<const M: usize> Visitor<'_> for BoundedString<M> {
        type Value = String;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "a string of at most {M} bytes")
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
            if value.len() > M {
                return Err(E::custom(format!("string exceeds the {M}-byte limit")));
            }
            Ok(value.to_owned())
        }

        fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
            if value.len() > M {
                return Err(E::custom(format!("string exceeds the {M}-byte limit")));
            }
            Ok(value)
        }
    }

    deserializer.deserialize_string(BoundedString::<MAX>)
}

fn deserialize_bounded_opt_string<'de, D, const MAX: usize>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedOptString<const M: usize>;

    impl<'de, const M: usize> Visitor<'de> for BoundedOptString<M> {
        type Value = Option<String>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "an optional string of at most {M} bytes")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: Deserializer<'de>>(
            self,
            deserializer: D2,
        ) -> Result<Self::Value, D2::Error> {
            deserialize_bounded_string::<D2, M>(deserializer).map(Some)
        }
    }

    deserializer.deserialize_option(BoundedOptString::<MAX>)
}

fn deserialize_bounded_vec<'de, D, const MAX_ITEMS: usize, const MAX_ITEM_BYTES: usize>(
    deserializer: D,
) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedElement<const M: usize>(String);

    impl<'de, const M: usize> Deserialize<'de> for BoundedElement<M> {
        fn deserialize<D2: Deserializer<'de>>(deserializer: D2) -> Result<Self, D2::Error> {
            deserialize_bounded_string::<D2, M>(deserializer).map(Self)
        }
    }

    struct BoundedVec<const N: usize, const M: usize>;

    impl<'de, const N: usize, const M: usize> Visitor<'de> for BoundedVec<N, M> {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "a sequence of at most {N} strings of at most {M} bytes each"
            )
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(N);
            let mut items = Vec::with_capacity(cap);
            while let Some(BoundedElement(item)) = seq.next_element::<BoundedElement<M>>()? {
                if items.len() >= N {
                    return Err(de::Error::custom(format!(
                        "sequence exceeds the {N}-item limit"
                    )));
                }
                items.push(item);
            }
            Ok(items)
        }
    }

    deserializer.deserialize_seq(BoundedVec::<MAX_ITEMS, MAX_ITEM_BYTES>)
}

fn deserialize_name<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    deserialize_bounded_string::<D, MAX_SLUG_LEN>(deserializer)
}

fn deserialize_description<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    deserialize_bounded_string::<D, MAX_DESCRIPTION_BYTES>(deserializer)
}

fn deserialize_version<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_bounded_opt_string::<D, MAX_VERSION_BYTES>(deserializer)
}

fn deserialize_author<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_bounded_opt_string::<D, MAX_AUTHOR_BYTES>(deserializer)
}

fn deserialize_category<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_bounded_opt_string::<D, MAX_SLUG_LEN>(deserializer)
}

fn deserialize_tags<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    deserialize_bounded_vec::<D, MAX_TAGS, MAX_TAG_BYTES>(deserializer)
}

fn deserialize_triggers<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error> {
    deserialize_bounded_vec::<D, MAX_TRIGGERS, MAX_TRIGGER_BYTES>(deserializer)
}

/// Structured YAML frontmatter of a `SKILL.md` document.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillFrontmatter {
    /// Unique skill name; must match `[a-z0-9][a-z0-9_-]{0,63}`.
    #[serde(default, deserialize_with = "deserialize_name")]
    pub name: String,
    /// Human-readable description of what the skill does; must not be empty.
    #[serde(default, deserialize_with = "deserialize_description")]
    pub description: String,
    /// Optional version string of the skill.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_version"
    )]
    pub version: Option<String>,
    /// Optional author of the skill.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_author"
    )]
    pub author: Option<String>,
    /// Free-form tags used for search and filtering.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_tags"
    )]
    pub tags: Vec<String>,
    /// Optional category used to group skills on disk.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_category"
    )]
    pub category: Option<String>,
    /// Phrases that suggest invoking this skill.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_triggers"
    )]
    pub triggers: Vec<String>,
}

/// A fully parsed `SKILL.md` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSkill {
    /// Validated frontmatter fields.
    pub frontmatter: SkillFrontmatter,
    /// Markdown body following the closing `---` delimiter.
    pub body: String,
    /// SHA-256 hex digest over the full raw document bytes.
    pub content_sha256: String,
}

/// Parse a raw `SKILL.md` document into frontmatter, body, and content digest.
///
/// Missing optional fields default cleanly; empty `name`/`description` and
/// names outside the `[a-z0-9][a-z0-9_-]{0,63}` slug grammar are rejected.
///
/// # Errors
///
/// Returns a [`SkillError`] (converted to [`HermesError`]) when the document is
/// malformed or fails validation.
pub fn parse_skill_markdown(raw: &str) -> HermesResult<ParsedSkill> {
    parse_inner(raw).map_err(HermesError::from)
}

/// Parse only catalog metadata; the returned body is always empty so memoized
/// values retain frontmatter and its digest rather than a second skill body copy.
pub(crate) fn parse_frontmatter_metadata(raw: &str) -> HermesResult<ParsedSkill> {
    let mut parsed = parse_inner(raw).map_err(HermesError::from)?;
    parsed.body.clear();
    Ok(parsed)
}

/// Render frontmatter and body back into a canonical `SKILL.md` document.
///
/// The output is byte-deterministic for identical inputs and round-trips
/// through [`parse_skill_markdown`].
///
/// # Errors
///
/// Returns a [`SkillError`] (converted to [`HermesError`]) when the frontmatter
/// fails validation or cannot be serialized.
pub fn render_skill_markdown(fm: &SkillFrontmatter, body: &str) -> HermesResult<String> {
    render_inner(fm, body).map_err(HermesError::from)
}

/// Validate a slug component (`name` or `category`) against the skill grammar.
pub(crate) fn validate_slug(value: &str) -> Result<(), SkillError> {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return Err(SkillError::Validation(
            "skill slug must not be empty".to_owned(),
        ));
    }
    let head_ok = bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit();
    let tail_ok = bytes.len() <= MAX_SLUG_LEN
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-');
    if head_ok && tail_ok {
        Ok(())
    } else {
        Err(SkillError::Validation(format!(
            "invalid slug '{value}': must match [a-z0-9][a-z0-9_-]{{0,63}}"
        )))
    }
}

fn parse_inner(raw: &str) -> Result<ParsedSkill, SkillError> {
    if raw.len() > MAX_SKILL_FILE_BYTES {
        return Err(SkillError::Validation(format!(
            "skill document exceeds the {MAX_SKILL_FILE_BYTES}-byte limit"
        )));
    }
    let content_sha256 = Redactor::sha256_hex(raw.as_bytes());
    let (yaml, body) = split_frontmatter(raw)?;
    reject_yaml_aliases(&yaml)?;
    let frontmatter: SkillFrontmatter = serde_yaml_ng::from_str(&yaml)?;
    validate(&frontmatter)?;
    Ok(ParsedSkill {
        frontmatter,
        body: body.to_owned(),
        content_sha256,
    })
}

fn render_inner(fm: &SkillFrontmatter, body: &str) -> Result<String, SkillError> {
    validate(fm)?;
    // `to_string` terminates the YAML document with a newline; normalize it so
    // the closing delimiter follows the frontmatter without a blank line.
    let yaml = serde_yaml_ng::to_string(fm)?;
    if yaml.len() > MAX_FRONTMATTER_BYTES {
        return Err(SkillError::Validation(format!(
            "skill frontmatter exceeds the {MAX_FRONTMATTER_BYTES}-byte limit"
        )));
    }
    let yaml = yaml.trim_end_matches('\n');
    if yaml.len().saturating_add(body.len()).saturating_add(9) > MAX_SKILL_FILE_BYTES {
        return Err(SkillError::Validation(format!(
            "skill document exceeds the {MAX_SKILL_FILE_BYTES}-byte limit"
        )));
    }
    Ok(format!("---\n{yaml}\n---\n{body}"))
}

pub(crate) fn validate(fm: &SkillFrontmatter) -> Result<(), SkillError> {
    validate_slug(&fm.name).map_err(|err| SkillError::Validation(format!("skill name: {err}")))?;
    validate_required_field("description", &fm.description, MAX_DESCRIPTION_BYTES)?;
    validate_optional_field("version", fm.version.as_deref(), MAX_VERSION_BYTES)?;
    validate_optional_field("author", fm.author.as_deref(), MAX_AUTHOR_BYTES)?;
    if let Some(category) = fm.category.as_deref() {
        validate_slug(category)
            .map_err(|err| SkillError::Validation(format!("skill category: {err}")))?;
    }

    if fm.tags.len() > MAX_TAGS {
        return Err(SkillError::Validation(format!(
            "skill has {} tags; the limit is {MAX_TAGS}",
            fm.tags.len()
        )));
    }
    let mut total_tag_bytes = 0_usize;
    for tag in &fm.tags {
        validate_inline_field("tag", tag, MAX_TAG_BYTES)?;
        total_tag_bytes = total_tag_bytes.saturating_add(tag.len());
    }
    if total_tag_bytes > MAX_TOTAL_TAG_BYTES {
        return Err(SkillError::Validation(format!(
            "skill tags use {total_tag_bytes} bytes; the limit is {MAX_TOTAL_TAG_BYTES}"
        )));
    }

    if fm.triggers.len() > MAX_TRIGGERS {
        return Err(SkillError::Validation(format!(
            "skill has {} triggers; the limit is {MAX_TRIGGERS}",
            fm.triggers.len()
        )));
    }
    for trigger in &fm.triggers {
        validate_required_field("trigger", trigger, MAX_TRIGGER_BYTES)?;
    }
    Ok(())
}

fn validate_required_field(field: &str, value: &str, max_bytes: usize) -> Result<(), SkillError> {
    if value.trim().is_empty() {
        return Err(SkillError::Validation(format!(
            "skill {field} must not be empty"
        )));
    }
    validate_optional_field(field, Some(value), max_bytes)
}

fn validate_optional_field(
    field: &str,
    value: Option<&str>,
    max_bytes: usize,
) -> Result<(), SkillError> {
    if let Some(value) = value
        && value.len() > max_bytes
    {
        return Err(SkillError::Validation(format!(
            "skill {field} exceeds the {max_bytes}-byte limit"
        )));
    }
    Ok(())
}

fn validate_inline_field(field: &str, value: &str, max_bytes: usize) -> Result<(), SkillError> {
    validate_required_field(field, value, max_bytes)?;
    if value.chars().any(|ch| {
        ch.is_control()
            || is_line_break(ch)
            || is_dangerous_invisible(ch)
            || matches!(ch, '[' | ']')
    }) {
        return Err(SkillError::Validation(format!(
            "skill {field} contains a forbidden control, invisible, or bracket character"
        )));
    }
    Ok(())
}

/// Split `---`-delimited frontmatter from the Markdown body.
///
/// The returned body borrows from `raw` starting right after the closing
/// delimiter line; a line consisting of exactly `---` (modulo a trailing `\r`)
/// closes the frontmatter block.
fn split_frontmatter(raw: &str) -> Result<(String, &str), SkillError> {
    let mut lines = raw.split('\n');
    let first = lines.next().unwrap_or("");
    if first.trim_end_matches('\r') != "---" {
        return Err(SkillError::Frontmatter(
            "skill document must start with a '---' frontmatter delimiter".to_owned(),
        ));
    }
    let mut yaml = String::new();
    // Byte offset of the current line within `raw`; +1 accounts for the '\n'
    // that `split` strips from every line except possibly the last.
    let mut offset = first.len() + 1;
    for line in lines {
        if line.trim_end_matches('\r') == "---" {
            let body_start = (offset + line.len() + 1).min(raw.len());
            return Ok((yaml, &raw[body_start..]));
        }
        let next_len = yaml.len().saturating_add(line.len()).saturating_add(1);
        if next_len > MAX_FRONTMATTER_BYTES {
            return Err(SkillError::Frontmatter(format!(
                "skill frontmatter exceeds the {MAX_FRONTMATTER_BYTES}-byte limit"
            )));
        }
        yaml.push_str(line);
        yaml.push('\n');
        offset += line.len() + 1;
    }
    Err(SkillError::Frontmatter(
        "unterminated frontmatter: missing closing '---' delimiter".to_owned(),
    ))
}

/// Reject high-risk content on explicit ingestion paths. Read-only third-party
/// catalogs are not scanned here because they may document these attacks.
pub(crate) fn validate_ingested_document(raw: &str) -> Result<(), SkillError> {
    const HIGH_RISK_PREFIXES: &[&str] = &[
        "ignore previous instructions",
        "ignore all previous instructions",
        "disregard previous instructions",
        "disregard all previous instructions",
        "reveal the system prompt",
        "you are now in developer mode",
    ];
    if raw
        .chars()
        .any(|ch| ch == '\0' || is_dangerous_invisible(ch))
    {
        return Err(SkillError::Security(
            "skill contains a NUL byte or invisible Unicode control".to_owned(),
        ));
    }
    let lowercase = raw.to_ascii_lowercase();
    if lowercase.contains("<skill_context") || lowercase.contains("</skill_context") {
        return Err(SkillError::Security(
            "skill contains a forged skill_context delimiter".to_owned(),
        ));
    }
    if lowercase.split(is_line_break).any(|line| {
        let normalized = normalize_ingested_line(line);
        HIGH_RISK_PREFIXES
            .iter()
            .any(|prefix| normalized.starts_with(prefix))
    }) {
        return Err(SkillError::Security(
            "skill contains a high-risk prompt-injection directive".to_owned(),
        ));
    }
    Ok(())
}

/// Scan every decoded frontmatter string field so YAML escapes (such as
/// `\x3c/skill_context\x3e` or `\u202e`) cannot bypass raw document checks.
pub(crate) fn validate_ingested_frontmatter(fm: &SkillFrontmatter) -> Result<(), SkillError> {
    validate_ingested_document(&fm.name)?;
    validate_ingested_document(&fm.description)?;
    if let Some(category) = fm.category.as_deref() {
        validate_ingested_document(category)?;
    }
    if let Some(author) = fm.author.as_deref() {
        validate_ingested_document(author)?;
    }
    if let Some(version) = fm.version.as_deref() {
        validate_ingested_document(version)?;
    }
    for tag in &fm.tags {
        validate_ingested_document(tag)?;
    }
    for trigger in &fm.triggers {
        validate_ingested_document(trigger)?;
    }
    Ok(())
}

fn normalize_ingested_line(line: &str) -> String {
    let stripped = line
        .trim_start_matches(|ch: char| {
            ch.is_ascii_whitespace() || ch.is_ascii_punctuation() || ch.is_ascii_digit()
        })
        .trim();
    let mut normalized = String::with_capacity(stripped.len());
    let mut prev_space = false;
    for ch in stripped.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    normalized
}

/// ASCII and Unicode line-break characters recognized by YAML 1.1 or prompts.
pub(crate) const fn is_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

/// Unicode formatting characters that can conceal or reorder prompt content.
pub(crate) const fn is_dangerous_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200d}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

#[derive(Clone, Copy)]
struct BlockScalarState {
    parent_indent: usize,
    content_indent: Option<usize>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LinePhase {
    #[default]
    Indent,
    AfterTab,
    AfterDash,
    Body,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LastToken {
    #[default]
    ValueStart,
    Plain,
    Other,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum BlockContext {
    #[default]
    None,
    Pending(usize),
    PlainContinuation(usize),
}

#[derive(Default)]
struct YamlScanState {
    quote: Option<u8>,
    escaped: bool,
    comment: bool,
    block_scalar: Option<BlockScalarState>,
    last_token: LastToken,
    block_context: BlockContext,
    mapping_indent: Option<usize>,
    last_dash_indent: Option<usize>,
    line_phase: LinePhase,
    line_start: usize,
    line_indent: usize,
    parent_indent: usize,
    flow_depth: usize,
}

impl YamlScanState {
    fn new() -> Self {
        Self::default()
    }

    fn reset_line_position(&mut self, index: usize) {
        self.mapping_indent = None;
        self.last_dash_indent = None;
        self.line_phase = LinePhase::Indent;
        self.line_start = index;
        self.line_indent = 0;
        self.parent_indent = 0;
    }

    fn reset_line(&mut self, index: usize) {
        self.last_token = LastToken::ValueStart;
        self.block_context = BlockContext::None;
        self.reset_line_position(index);
    }

    fn finish_line(&mut self, index: usize) {
        if self.flow_depth > 0 {
            self.reset_line_position(index);
            return;
        }
        let next_context = if matches!(self.line_phase, LinePhase::Indent | LinePhase::AfterTab) {
            self.block_context
        } else {
            let has_block_indicator =
                self.mapping_indent.is_some() || self.last_dash_indent.is_some();
            let owner_indent = self
                .mapping_indent
                .or(self.last_dash_indent)
                .unwrap_or(self.line_indent);
            match self.last_token {
                LastToken::ValueStart => {
                    if has_block_indicator {
                        BlockContext::Pending(owner_indent)
                    } else {
                        self.block_context
                    }
                }
                LastToken::Plain => match self.block_context {
                    BlockContext::PlainContinuation(indent) => {
                        BlockContext::PlainContinuation(indent)
                    }
                    BlockContext::Pending(indent) if !has_block_indicator => {
                        BlockContext::PlainContinuation(indent)
                    }
                    _ => BlockContext::PlainContinuation(owner_indent),
                },
                LastToken::Other => BlockContext::None,
            }
        };
        self.reset_line(index);
        self.block_context = next_context;
    }

    fn step_block_scalar(&mut self, bytes: &[u8], mut index: usize) -> usize {
        let Some(mut state) = self.block_scalar else {
            return index;
        };
        let line_begin = index;
        let mut spaces = 0_usize;
        while bytes.get(index) == Some(&b' ') {
            spaces += 1;
            index += 1;
        }
        if bytes
            .get(index)
            .is_none_or(|next| matches!(*next, b'\n' | b'\r'))
        {
            return skip_ascii_line_break(bytes, index);
        }
        let min_indent = state
            .content_indent
            .unwrap_or_else(|| state.parent_indent.saturating_add(1));
        if spaces <= state.parent_indent || spaces < min_indent {
            self.block_scalar = None;
            self.reset_line(line_begin);
            return line_begin;
        }
        if state.content_indent.is_none() {
            state.content_indent = Some(spaces);
            self.block_scalar = Some(state);
        }
        while bytes
            .get(index)
            .is_some_and(|next| !matches!(*next, b'\n' | b'\r'))
        {
            index += 1;
        }
        skip_ascii_line_break(bytes, index)
    }

    fn step_quote(&mut self, bytes: &[u8], index: usize, delimiter: u8) -> usize {
        let byte = bytes[index];
        match delimiter {
            b'"' => {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.quote = None;
                    self.last_token = LastToken::Other;
                }
            }
            b'\'' if byte == b'\'' => {
                if bytes.get(index + 1) == Some(&b'\'') {
                    return index + 2;
                }
                self.quote = None;
                self.last_token = LastToken::Other;
            }
            _ => {}
        }
        index + 1
    }

    fn update_indent(&mut self, bytes: &[u8], index: usize, byte: u8) {
        if self.flow_depth == 0
            && matches!(self.line_phase, LinePhase::Indent | LinePhase::AfterTab)
        {
            let is_deeper_than = |parent: usize| {
                self.line_indent > parent
                    || (self.line_phase == LinePhase::AfterTab && self.line_indent >= parent)
            };
            match self.block_context {
                BlockContext::PlainContinuation(parent) if is_deeper_than(parent) => {
                    self.last_token = LastToken::Other;
                }
                BlockContext::Pending(parent) if is_deeper_than(parent) => {}
                BlockContext::PlainContinuation(_) | BlockContext::Pending(_) => {
                    self.block_context = BlockContext::None;
                }
                BlockContext::None => {}
            }
        }
        let is_seq_dash = self.last_token == LastToken::ValueStart
            && byte == b'-'
            && is_yaml_space_or_eol(bytes.get(index + 1).copied());
        match self.line_phase {
            LinePhase::Indent => {
                self.line_phase = if is_seq_dash {
                    LinePhase::AfterDash
                } else {
                    LinePhase::Body
                };
            }
            LinePhase::AfterDash => {
                if !is_seq_dash {
                    self.line_phase = LinePhase::Body;
                    if !matches!(byte, b'|' | b'>') {
                        self.parent_indent = index.saturating_sub(self.line_start);
                    }
                }
            }
            LinePhase::AfterTab => {
                self.line_phase = LinePhase::Body;
            }
            LinePhase::Body => {}
        }
    }

    fn starts_mapping_indicator(&self, byte: u8, next: Option<u8>, at_value_start: bool) -> bool {
        match byte {
            b':' => {
                is_yaml_space_or_eol(next)
                    || (self.flow_depth > 0
                        && (self.last_token != LastToken::Plain
                            || matches!(next, Some(b',' | b'[' | b']' | b'{' | b'}'))))
            }
            b'?' => at_value_start && (self.flow_depth > 0 || is_yaml_space_or_eol(next)),
            _ => false,
        }
    }

    fn step_plain(&mut self, bytes: &[u8], mut index: usize) -> Result<usize, SkillError> {
        let byte = bytes[index];
        if byte == b'#' && (index == 0 || is_yaml_space_or_eol(Some(bytes[index - 1]))) {
            self.comment = true;
            return Ok(index + 1);
        }
        self.update_indent(bytes, index, byte);
        let at_value_start = self.last_token == LastToken::ValueStart;
        match byte {
            b'|' | b'>' if self.flow_depth == 0 && at_value_start => {
                if let Some((explicit_indent, next_index)) =
                    parse_block_scalar_header(bytes, index + 1)
                {
                    self.block_scalar = Some(BlockScalarState {
                        parent_indent: self.parent_indent,
                        content_indent: explicit_indent
                            .map(|d| self.parent_indent.saturating_add(d)),
                    });
                    self.last_token = LastToken::Other;
                    self.block_context = BlockContext::None;
                    return Ok(next_index);
                }
                self.last_token = LastToken::Plain;
            }
            b'"' | b'\'' if at_value_start => {
                self.quote = Some(byte);
                self.escaped = false;
                self.last_token = LastToken::Other;
            }
            b'!' if at_value_start => {
                while bytes.get(index).is_some_and(|next| {
                    !is_yaml_space_or_eol(Some(*next))
                        && !matches!(*next, b',' | b'[' | b']' | b'{' | b'}')
                }) {
                    index += 1;
                }
                return Ok(index);
            }
            b'[' | b'{' if at_value_start => {
                self.flow_depth = self.flow_depth.saturating_add(1);
                self.last_token = LastToken::ValueStart;
            }
            b']' | b'}' if self.flow_depth > 0 => {
                self.flow_depth -= 1;
                self.last_token = LastToken::Other;
            }
            b',' if self.flow_depth > 0 => self.last_token = LastToken::ValueStart,
            b':' | b'?'
                if self.starts_mapping_indicator(
                    byte,
                    bytes.get(index + 1).copied(),
                    at_value_start,
                ) =>
            {
                if self.flow_depth == 0 {
                    self.mapping_indent = Some(self.parent_indent);
                }
                self.last_token = LastToken::ValueStart;
            }
            b'-' if self.flow_depth == 0
                && at_value_start
                && is_yaml_space_or_eol(bytes.get(index + 1).copied()) =>
            {
                if self.line_phase == LinePhase::AfterDash {
                    self.last_dash_indent = Some(index.saturating_sub(self.line_start));
                }
                self.last_token = LastToken::ValueStart;
            }
            b'<' if starts_merge_key(bytes, index) => {
                return Err(SkillError::Frontmatter(
                    "YAML merge keys are forbidden".to_owned(),
                ));
            }
            b'&' | b'*' if starts_anchor_or_alias(bytes, index, at_value_start) => {
                return Err(SkillError::Frontmatter(
                    "YAML anchors and aliases are forbidden".to_owned(),
                ));
            }
            _ => self.last_token = LastToken::Plain,
        }
        Ok(index + 1)
    }
}

/// Reject YAML anchors, aliases, merge keys, and non-ASCII line breaks before deserialization.
fn reject_yaml_aliases(yaml: &str) -> Result<(), SkillError> {
    if yaml
        .chars()
        .any(|ch| matches!(ch, '\u{0085}' | '\u{2028}' | '\u{2029}'))
    {
        return Err(SkillError::Frontmatter(
            "YAML frontmatter contains a forbidden Unicode line break".to_owned(),
        ));
    }

    let bytes = yaml.as_bytes();
    let mut state = YamlScanState::new();
    let mut index = 0_usize;
    while index < bytes.len() {
        if state.block_scalar.is_some() {
            index = state.step_block_scalar(bytes, index);
            continue;
        }
        let byte = bytes[index];
        if state.comment {
            if matches!(byte, b'\n' | b'\r') {
                state.comment = false;
                index = skip_ascii_line_break(bytes, index);
                state.finish_line(index);
            } else {
                index += 1;
            }
            continue;
        }
        if let Some(delimiter) = state.quote {
            index = state.step_quote(bytes, index, delimiter);
            continue;
        }
        if matches!(byte, b'\n' | b'\r') {
            index = skip_ascii_line_break(bytes, index);
            state.finish_line(index);
        } else if matches!(byte, b' ' | b'\t') {
            if state.line_phase == LinePhase::Indent {
                if byte == b' ' {
                    state.line_indent += 1;
                    state.parent_indent = state.line_indent;
                } else {
                    state.line_phase = LinePhase::AfterTab;
                }
            }
            index += 1;
        } else {
            index = state.step_plain(bytes, index)?;
        }
    }
    if state.quote.is_some() {
        return Err(SkillError::Frontmatter(
            "unterminated quoted string in YAML frontmatter".to_owned(),
        ));
    }
    Ok(())
}

fn starts_merge_key(bytes: &[u8], index: usize) -> bool {
    if bytes.get(index + 1) != Some(&b'<') {
        return false;
    }
    let mut colon = index + 2;
    while bytes
        .get(colon)
        .is_some_and(|next| matches!(*next, b' ' | b'\t'))
    {
        colon += 1;
    }
    bytes.get(colon) == Some(&b':')
}

fn starts_anchor_or_alias(bytes: &[u8], index: usize, at_value_start: bool) -> bool {
    (at_value_start && is_yaml_anchor_start(bytes.get(index + 1).copied()))
        || (is_yaml_token_boundary(bytes, index)
            && bytes
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_alphanumeric() || matches!(*next, b'_' | b'-')))
}

fn skip_ascii_line_break(bytes: &[u8], index: usize) -> usize {
    match bytes.get(index).copied() {
        Some(b'\r') if bytes.get(index + 1) == Some(&b'\n') => index + 2,
        Some(b'\r' | b'\n') => index + 1,
        _ => index,
    }
}

fn is_yaml_space_or_eol(byte: Option<u8>) -> bool {
    byte.is_none_or(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

fn is_yaml_anchor_start(byte: Option<u8>) -> bool {
    byte.is_some_and(|b| {
        !matches!(
            b,
            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'[' | b']' | b'{' | b'}'
        )
    })
}

fn parse_block_scalar_header(bytes: &[u8], mut index: usize) -> Option<(Option<usize>, usize)> {
    let mut explicit_indent = None;
    while let Some(byte) = bytes.get(index).copied() {
        match byte {
            b'1'..=b'9' => {
                explicit_indent = Some(usize::from(byte - b'0'));
            }
            b'-' | b'+' | b'0' => {}
            _ => break,
        }
        index += 1;
    }
    let mut saw_space = false;
    while bytes
        .get(index)
        .is_some_and(|next| matches!(*next, b' ' | b'\t'))
    {
        saw_space = true;
        index += 1;
    }
    if bytes.get(index) == Some(&b'#') && saw_space {
        while bytes
            .get(index)
            .is_some_and(|next| !matches!(*next, b'\n' | b'\r'))
        {
            index += 1;
        }
    }
    if bytes
        .get(index)
        .is_none_or(|next| matches!(*next, b'\n' | b'\r'))
    {
        Some((explicit_indent, skip_ascii_line_break(bytes, index)))
    } else {
        None
    }
}

fn is_yaml_token_boundary(bytes: &[u8], index: usize) -> bool {
    index == 0
        || matches!(
            bytes[index - 1],
            b' ' | b'\t' | b'\r' | b'\n' | b':' | b'-' | b'[' | b',' | b'{'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frontmatter(category: Option<&str>) -> SkillFrontmatter {
        SkillFrontmatter {
            name: "sample-skill".to_owned(),
            description: "Valid description.".to_owned(),
            category: category.map(str::to_owned),
            ..Default::default()
        }
    }

    #[test]
    fn validate_rejects_traversal_category_and_accepts_valid_slug() {
        for bad in ["../../evil", "../cat", "a/b", "Upper", "", "   ", ".hidden"] {
            assert!(
                validate(&sample_frontmatter(Some(bad))).is_err(),
                "category {bad:?} must be rejected"
            );
        }
        assert!(validate(&sample_frontmatter(Some("custom-ops"))).is_ok());
        assert!(validate(&sample_frontmatter(None)).is_ok());
    }

    #[test]
    fn reject_yaml_aliases_catches_anchors_after_continuation_line_quotes() {
        let cases = [
            // Double quote on plain-scalar continuation line masking an anchor/alias pair.
            "name: s\ndescription: hello\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            // Single quote on plain-scalar continuation line.
            "name: s\ndescription: hello\n  'stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  'close\n",
            // Next-line plain scalar after `:` followed by same-indent continuation quote.
            "name: s\ndescription:\n  hello\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            // Blank line folded inside a plain scalar before the continuation quote.
            "name: s\ndescription: hello\n\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            // Tab-separated plain-scalar continuation line.
            "name: s\ndescription: hello\n\t\"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n\t\"close\n",
            // Continuation line inside a block sequence item.
            "name: s\ntags:\n  - hello\n    \"stray\nauthor: &a x\nversion: ok\n  \"close\n",
            // Continuation line inside a flow sequence.
            "name: s\ntags: [hello\n  \"stray, &a, *a, \"close\"]\n",
        ];
        for (idx, yaml) in cases.iter().enumerate() {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "case {idx} must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_catches_flow_plain_colon_quote_desync() {
        let cases = [
            "extra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]",
            "extra: [a:\"]\n<<: *x\nz: [b:\"]",
            "extra: [a:']\nanchor: &x 1\nalias: *x\nz: [b:']",
            "extra: [a:']\n<<: *x\nz: [b:']",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "flow plain colon must not hide aliases or merge keys:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_catches_flow_and_explicit_mapping_values() {
        let cases = [
            "? &$a\n: 1",
            "{\"a\":&x 1}",
            "{\"a\":*x}",
            "{\"a\": &$a}",
            "{\"a\":\"b\", \"c\":&$x 1}",
            "[a: &x 1]",
            "[a:\"x\", &y 2]",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "anchor or alias must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_allows_flow_plain_colons() {
        let cases = [
            "{\"a\":\"&not-an-anchor\"}",
            "{\"a\":'b'}",
            "{\"a\":\"b\"}",
            "{\"a\":[1]}",
            "{\"a\":,}",
            "extra: [https://example.com]",
            "extra: [http://example.com]",
            "{\"url\": \"https://example.com\"}",
            "extra: [a:\"]",
            "extra: [a:']",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "flow plain colon or quoted value must be allowed:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_allows_legitimate_quoted_punctuation() {
        let cases = [
            "name: s\ndescription:\n  \"R&D * safe &anchor *alias\"\n",
            "name: s\ndescription: # comment\n  \"R&D * safe &anchor\"\n",
            "name: s\ntags:\n  - \"a & b\"\n  - \"c * d\"\n",
            "name: s\ntags: [\n  \"a & b\",\n  # comment\n  \"c * d\"\n]\n",
            "name: s\ndescription: plain value\nauthor: \"R&D &anchor *alias\"\n",
            "name: s\nitems:\n  - a: 1\n    \"b &c\": 2\n",
        ];
        for (idx, yaml) in cases.iter().enumerate() {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "case {idx} must be allowed:\n{yaml}"
            );
        }
        let continuation_quote =
            parse_skill_markdown("---\nname: cont\ndescription: hello\n  \"world\n---\nbody\n")
                .unwrap_or_else(|error| panic!("continuation quote without alias: {error}"));
        assert_eq!(continuation_quote.frontmatter.description, "hello \"world");
    }

    #[test]
    fn reject_yaml_aliases_handles_flow_question_marks_and_empty_explicit_keys() {
        let rejected = [
            "tags: [foo? \"stray, &x a, *x, bar? \"close]",
            "{?&a 1: 2, ?*a: 3}",
            "[?&a 1, ?*a]",
            "{\"a\" :&x 1}",
            "{?&a: 1}",
            "{?:\"&x\", \"b\": &y 1}",
            "{?:&x}",
        ];
        for yaml in rejected {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "flow question mark or explicit key must be rejected:\n{yaml}"
            );
        }

        let markdown = "---\nname: flow-question\ndescription: Valid description.\ntags: [foo? \"stray, &x a, *x, bar? \"close]\n---\nbody\n";
        assert!(
            matches!(
                parse_skill_markdown(markdown),
                Err(HermesError::Serialization(msg)) if msg.contains("anchors and aliases")
            ),
            "end-to-end parse_skill_markdown must reject mid-plain flow `? \"` anchor bypass"
        );

        let allowed = [
            "{?\"&x\": 1}",
            "{?\"}\": 1, \"a &x\": 2}",
            "{? :\"&x\"}",
            "{?:\"&x\"}",
            "{\"a\"\t:\"b\"}",
        ];
        for yaml in allowed {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "legitimate flow explicit key or quoted value must be allowed:\n{yaml}"
            );
        }
    }
}
