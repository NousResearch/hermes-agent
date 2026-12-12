//! Slash-command skill invocations rendered into the **user message channel**.
//!
//! Prompt-caching invariant (CRITICAL): invoking a skill with `/<skill-name>`
//! must NEVER mutate the system prompt. The system prompt — including the
//! compact skill catalog index — stays byte-stable across turns so provider
//! prompt caches keep hitting. Instead, the invoked skill's body is wrapped in
//! a clearly delimited `<skill_context>` block and prepended to the user's own
//! task text, producing a single self-contained user message.

use crate::registry::SkillRecord;

/// A skill invocation rendered as a user-channel message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillInjection {
    /// Name of the invoked skill.
    pub skill_name: String,
    /// Fully rendered user message: `<skill_context>` block plus user prompt.
    pub rendered_user_message: String,
}

/// Extract a `/<skill-name>` invocation and its trailing task text from raw input.
///
/// Returns `None` when the input does not start with `/` or the skill-name
/// token contains characters outside `[A-Za-z0-9_-]`. The task text is the
/// remainder of the input, trimmed.
// The explicit lifetime is part of this crate's pinned public signature.
#[allow(clippy::needless_lifetimes)]
#[must_use]
pub fn parse_slash_skill<'a>(input: &'a str) -> Option<(&'a str, &'a str)> {
    let rest = input.trim_start().strip_prefix('/')?;
    let name_len = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let name = &rest[..name_len];
    if !is_invocation_name(name) {
        return None;
    }
    Some((name, rest[name_len..].trim()))
}

/// Render the skill body and user prompt into one user-channel message.
///
/// The output is `<skill_context name="...">...</skill_context>` followed by a
/// blank line and the user's prompt verbatim. The system prompt is never
/// touched.
#[must_use]
pub fn build_user_message_injection(
    skill: &SkillRecord,
    body: &str,
    user_prompt: &str,
) -> SkillInjection {
    let rendered_user_message = format!(
        "<skill_context name=\"{}\">\n{body}\n</skill_context>\n\n{user_prompt}",
        skill.name
    );
    SkillInjection {
        skill_name: skill.name.clone(),
        rendered_user_message,
    }
}

fn is_invocation_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}
