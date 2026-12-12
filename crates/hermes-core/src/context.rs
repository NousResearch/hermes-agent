//! Workspace-confined loader for `SOUL.md` and `AGENTS.md` context files.
//!
//! Enforces Hermes's context-loading invariants:
//! - Strictly confined inside the session working directory (never leaks parent
//!   directories or unrelated `~/.claude`/`~/.codex` trees).
//! - Deterministic head+tail truncation past `max_chars` so system prompt caching
//!   remains bounded and byte-stable.

use std::path::{Path, PathBuf};

use crate::error::{HermesError, HermesResult};
use crate::paths::HermesHome;

/// Default hard cap for individual context files or subdirectory hints.
pub const DEFAULT_CONTEXT_MAX_CHARS: usize = 32_000;

/// Loaded persona and project context artifacts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadedContext {
    /// Optional persona content from `<HERMES_HOME>/SOUL.md`.
    pub soul: Option<String>,
    /// Project instruction files discovered inside the working directory.
    pub project_files: Vec<(String, String)>,
}

impl LoadedContext {
    /// Render a deterministic, byte-stable system prompt prefix.
    pub fn render_system_prefix(&self, personality: &str) -> String {
        let mut sections = Vec::new();
        if let Some(soul) = &self.soul {
            sections.push(format!("# Persona (SOUL.md)\n\n{}", soul.trim()));
        } else {
            sections.push(format!(
                "# Hermes Agent\n\nYou are Hermes, an autonomous, security-conscious AI engineering agent (personality: {personality})."
            ));
        }
        for (rel, body) in &self.project_files {
            sections.push(format!("# Project Context ({rel})\n\n{}", body.trim()));
        }
        sections.join("\n\n---\n\n")
    }
}

/// Load `SOUL.md` (from `home`) and CWD-local instruction files (`AGENTS.md`, `HERMES.md`).
pub fn load_startup_context(
    home: &HermesHome,
    cwd: &Path,
    max_chars: usize,
) -> HermesResult<LoadedContext> {
    let cap = if max_chars == 0 {
        DEFAULT_CONTEXT_MAX_CHARS
    } else {
        max_chars
    };
    let soul = read_capped_if_present(&home.soul_file(), cap)?;

    let mut project_files = Vec::new();
    let canonical_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    for candidate in ["AGENTS.md", "HERMES.md", ".hermes/context.md"] {
        let path = canonical_cwd.join(candidate);
        if let Some(content) = read_confined_capped(&canonical_cwd, &path, cap)? {
            project_files.push((candidate.to_owned(), content));
        }
    }

    Ok(LoadedContext {
        soul,
        project_files,
    })
}

/// Load a subdirectory `AGENTS.md` hint strictly inside `workspace_root`.
pub fn load_subdirectory_hint(
    workspace_root: &Path,
    subdir: &Path,
    max_chars: usize,
) -> HermesResult<Option<String>> {
    let cap = if max_chars == 0 {
        DEFAULT_CONTEXT_MAX_CHARS
    } else {
        max_chars
    };
    let canonical_root = workspace_root.canonicalize()?;
    let target = subdir.join("AGENTS.md");
    read_confined_capped(&canonical_root, &target, cap)
}

/// Head+tail truncate UTF-8 text cleanly at char boundaries when exceeding `max_chars`.
pub fn truncate_head_tail(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    if max_chars < 64 {
        return text.chars().take(max_chars).collect();
    }
    let budget = max_chars.saturating_sub(48);
    let head_len = (budget * 65) / 100;
    let tail_len = budget.saturating_sub(head_len);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total.saturating_sub(tail_len)).collect();
    let omitted = total.saturating_sub(head_len + tail_len);
    format!("{head}\n\n[... {omitted} chars truncated ...]\n\n{tail}")
}

fn read_capped_if_present(path: &Path, max_chars: usize) -> HermesResult<Option<String>> {
    if !path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)?;
    Ok(Some(truncate_head_tail(&raw, max_chars)))
}

fn read_confined_capped(
    canonical_root: &Path,
    candidate: &Path,
    max_chars: usize,
) -> HermesResult<Option<String>> {
    if !candidate.exists() {
        return Ok(None);
    }
    let canonical_file: PathBuf = candidate.canonicalize()?;
    if !canonical_file.starts_with(canonical_root) {
        return Err(HermesError::Security(format!(
            "refusing context file outside workspace root: {}",
            candidate.display()
        )));
    }
    if !canonical_file.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&canonical_file)?;
    Ok(Some(truncate_head_tail(&raw, max_chars)))
}
