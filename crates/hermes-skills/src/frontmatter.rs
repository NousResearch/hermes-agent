//! Parsing and rendering of `agentskills.io`-compatible `SKILL.md` documents.
//!
//! A skill document is a `---`-delimited YAML frontmatter block followed by a
//! Markdown body. Parsing computes a SHA-256 digest over the raw document so
//! skill content can be tracked byte-stably across discovery runs (which keeps
//! prompt-cache-visible catalog output deterministic).

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};

use crate::error::SkillError;

/// Maximum slug length accepted by [`validate_slug`] (`[a-z0-9][a-z0-9_-]{0,63}`).
const MAX_SLUG_LEN: usize = 64;

/// Structured YAML frontmatter of a `SKILL.md` document.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillFrontmatter {
    /// Unique skill name; must match `[a-z0-9][a-z0-9_-]{0,63}`.
    #[serde(default)]
    pub name: String,
    /// Human-readable description of what the skill does; must not be empty.
    #[serde(default)]
    pub description: String,
    /// Optional version string of the skill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Optional author of the skill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// Free-form tags used for search and filtering.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Optional category used to group skills on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Phrases that suggest invoking this skill.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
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
    let content_sha256 = Redactor::sha256_hex(raw.as_bytes());
    let (yaml, body) = split_frontmatter(raw)?;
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
    let yaml = yaml.trim_end_matches('\n');
    Ok(format!("---\n{yaml}\n---\n{body}"))
}

fn validate(fm: &SkillFrontmatter) -> Result<(), SkillError> {
    validate_slug(&fm.name).map_err(|err| SkillError::Validation(format!("skill name: {err}")))?;
    if fm.description.trim().is_empty() {
        return Err(SkillError::Validation(
            "skill description must not be empty".to_owned(),
        ));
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
        yaml.push_str(line);
        yaml.push('\n');
        offset += line.len() + 1;
    }
    Err(SkillError::Frontmatter(
        "unterminated frontmatter: missing closing '---' delimiter".to_owned(),
    ))
}
