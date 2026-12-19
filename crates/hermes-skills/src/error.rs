//! Skill-specific error taxonomy that converts into the shared [`HermesError`].
//!
//! Public skill APIs surface `hermes_core::HermesResult`; [`SkillError`] is
//! the richer internal taxonomy so callers that want fine-grained matching can
//! consume it before conversion.

use hermes_core::HermesError;
use thiserror::Error;

/// Errors raised while parsing, discovering, or mutating agent skills.
#[derive(Debug, Error)]
pub enum SkillError {
    /// YAML frontmatter is missing, malformed, or unparsable.
    #[error("skill frontmatter error: {0}")]
    Frontmatter(String),

    /// Skill content or metadata failed validation (bad slug, empty fields, ...).
    #[error("skill validation error: {0}")]
    Validation(String),

    /// The requested skill does not exist in any configured root.
    #[error("skill not found: {0}")]
    NotFound(String),

    /// Conflicting skill state, e.g. a skill with the same name already exists.
    #[error("skill conflict: {0}")]
    Conflict(String),

    /// Path confinement, traversal, or symlink refusal.
    #[error("skill security refusal: {0}")]
    Security(String),

    /// Underlying filesystem failure.
    #[error("skill I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// YAML (de)serialization failure.
    #[error("skill YAML error: {0}")]
    Yaml(#[from] serde_yaml_ng::Error),
}

impl From<SkillError> for HermesError {
    fn from(err: SkillError) -> Self {
        match err {
            SkillError::Frontmatter(msg) => {
                HermesError::Serialization(format!("skill frontmatter: {msg}"))
            }
            SkillError::Validation(msg) => HermesError::Validation(msg),
            SkillError::NotFound(msg) => HermesError::NotFound(msg),
            SkillError::Conflict(msg) => HermesError::Validation(format!("skill conflict: {msg}")),
            SkillError::Security(msg) => HermesError::Security(msg),
            SkillError::Io(err) => HermesError::Io(err),
            SkillError::Yaml(err) => HermesError::Serialization(err.to_string()),
        }
    }
}
