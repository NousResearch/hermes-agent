//! Workspace-confined loader for `SOUL.md` and `AGENTS.md` context files.
//!
//! Enforces Hermes's context-loading invariants:
//! - Strictly confined inside the session working directory (never leaks parent
//!   directories or unrelated `~/.claude`/`~/.codex` trees).
//! - Deterministic head+tail truncation past `max_chars` so system prompt caching
//!   remains bounded and byte-stable.

use std::io::{ErrorKind, Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::{HermesError, HermesResult};
use crate::paths::{HermesHome, open_regular_nofollow};

/// Default hard cap for individual context files or subdirectory hints.
pub const DEFAULT_CONTEXT_MAX_CHARS: usize = 32_000;

/// Maximum permitted value for `context_file_max_chars` (1,000,000 Unicode scalar values).
pub const MAX_CONTEXT_FILE_MAX_CHARS: usize = 1_000_000;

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
        max_chars.min(MAX_CONTEXT_FILE_MAX_CHARS)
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
        max_chars.min(MAX_CONTEXT_FILE_MAX_CHARS)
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
    let head_len = budget.saturating_mul(65) / 100;
    let tail_len = budget.saturating_sub(head_len);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total.saturating_sub(tail_len)).collect();
    let omitted = total.saturating_sub(head_len.saturating_add(tail_len));
    format!("{head}\n\n[... {omitted} chars truncated ...]\n\n{tail}")
}

fn read_capped_if_present(path: &Path, max_chars: usize) -> HermesResult<Option<String>> {
    read_file_head_tail_bounded(path, max_chars)
}

fn read_confined_capped(
    canonical_root: &Path,
    candidate: &Path,
    max_chars: usize,
) -> HermesResult<Option<String>> {
    match std::fs::symlink_metadata(candidate) {
        Ok(meta) => {
            if meta.is_dir() {
                return Ok(None);
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    }
    let canonical_file: PathBuf = candidate.canonicalize().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            HermesError::Security(format!(
                "refusing dangling symlink context file: {}",
                candidate.display()
            ))
        } else {
            err.into()
        }
    })?;
    if !canonical_file.starts_with(canonical_root) {
        return Err(HermesError::Security(format!(
            "refusing context file outside workspace root: {}",
            candidate.display()
        )));
    }
    read_file_head_tail_bounded(&canonical_file, max_chars)
}

fn decode_utf8_prefix<'a>(bytes: &'a [u8], path: &Path) -> HermesResult<&'a str> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(text),
        Err(err) if err.error_len().is_none() => std::str::from_utf8(&bytes[..err.valid_up_to()])
            .map_err(|_| {
                HermesError::Validation(format!(
                    "context file must contain valid UTF-8: {}",
                    path.display()
                ))
            }),
        Err(_) => Err(HermesError::Validation(format!(
            "context file must contain valid UTF-8: {}",
            path.display()
        ))),
    }
}

fn read_file_head_tail_bounded(path: &Path, max_chars: usize) -> HermesResult<Option<String>> {
    let Some((mut file, meta)) = open_regular_nofollow(path, "context file", true)? else {
        return Ok(None);
    };
    let cap = max_chars.min(MAX_CONTEXT_FILE_MAX_CHARS);
    if cap == 0 {
        return Ok(Some(String::new()));
    }
    // Every UTF-8 scalar occupies 1..=4 bytes, so <= 4 * cap bytes covers all files
    // containing at most `cap` chars while strictly bounding allocation.
    let max_bytes = (cap as u64).saturating_mul(4);
    if meta.len() <= max_bytes {
        let mut buf = Vec::new();
        (&mut file)
            .take(max_bytes.saturating_add(1))
            .read_to_end(&mut buf)?;
        if (buf.len() as u64) <= max_bytes {
            let raw = String::from_utf8(buf).map_err(|_| {
                HermesError::Validation(format!(
                    "context file must contain valid UTF-8: {}",
                    path.display()
                ))
            })?;
            return Ok(Some(truncate_head_tail(&raw, cap)));
        }
    }

    let (head_len, tail_len) = if cap < 64 {
        (cap, 0)
    } else {
        let budget = cap.saturating_sub(48);
        let head = budget.saturating_mul(65) / 100;
        (head, budget.saturating_sub(head))
    };

    let head_read = (head_len as u64).saturating_mul(4).saturating_add(4);
    file.seek(SeekFrom::Start(0))?;
    let mut head_buf = Vec::new();
    (&mut file).take(head_read).read_to_end(&mut head_buf)?;
    let head: String = decode_utf8_prefix(&head_buf, path)?
        .chars()
        .take(head_len)
        .collect();
    if cap < 64 {
        return Ok(Some(head));
    }

    let actual_len = file.seek(SeekFrom::End(0))?;
    let tail_read = (tail_len as u64)
        .saturating_mul(4)
        .saturating_add(4)
        .min(actual_len);
    let tail_start = actual_len.saturating_sub(tail_read);
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail_buf = Vec::new();
    (&mut file).take(tail_read).read_to_end(&mut tail_buf)?;
    let skip = if tail_start > 0 {
        tail_buf
            .iter()
            .take(3)
            .take_while(|&&byte| (byte & 0xC0) == 0x80)
            .count()
    } else {
        0
    };
    let tail_str = std::str::from_utf8(&tail_buf[skip..]).map_err(|_| {
        HermesError::Validation(format!(
            "context file must contain valid UTF-8: {}",
            path.display()
        ))
    })?;
    let tail_chars = tail_str.chars().count();
    let tail: String = tail_str
        .chars()
        .skip(tail_chars.saturating_sub(tail_len))
        .collect();
    let omitted_bytes = actual_len
        .saturating_sub(head.len() as u64)
        .saturating_sub(tail.len() as u64);
    if omitted_bytes == 0 {
        return Ok(Some(format!("{head}{tail}")));
    }
    Ok(Some(format!(
        "{head}\n\n[... {omitted_bytes} bytes truncated ...]\n\n{tail}"
    )))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::io::{Seek, SeekFrom, Write};

    use super::*;

    #[test]
    fn bounded_context_handles_large_sparse_files_multibyte_tails_and_usize_max() {
        assert_eq!(truncate_head_tail("hello", usize::MAX), "hello");
        // Exercise `budget.saturating_mul(65)` without overflow via direct branch.
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        let work = dir.path().join("work");
        std::fs::create_dir_all(home.root()).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        // 50 MiB sparse AGENTS.md must read bounded head+tail without OOM.
        let huge = work.join("AGENTS.md");
        let mut f = std::fs::File::create(&huge).unwrap();
        f.write_all(b"HEAD-MARKER-").unwrap();
        f.set_len(50 * 1024 * 1024).unwrap();
        f.seek(SeekFrom::End(-12)).unwrap();
        f.write_all(b"-TAIL-MARKER").unwrap();
        drop(f);

        // Multi-byte HERMES.md where tail seek lands mid-codepoint.
        let mb = format!("ab{}xy", "🦀".repeat(400));
        std::fs::write(work.join("HERMES.md"), &mb).unwrap();

        let ctx = load_startup_context(&home, &work, 100).unwrap();
        assert_eq!(ctx.project_files.len(), 2);
        let (_, agents) = &ctx.project_files[0];
        assert!(agents.starts_with("HEAD-MARKER-"));
        assert!(agents.ends_with("-TAIL-MARKER"));
        assert!(agents.contains("bytes truncated"));
        assert!(agents.len() < 1024);

        let (_, hermes) = &ctx.project_files[1];
        assert!(hermes.starts_with("ab🦀"));
        assert!(hermes.ends_with("🦀xy"));
        assert!(hermes.contains("bytes truncated"));

        // Sub-64 cap also stays bounded.
        let small = load_startup_context(&home, &work, 12).unwrap();
        assert_eq!(small.project_files[0].1, "HEAD-MARKER-");
    }

    #[cfg(unix)]
    #[test]
    fn soul_md_rejects_symlinks_and_dangling_workspace_symlink_fails_closed() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        let work = dir.path().join("work");
        std::fs::create_dir_all(home.root()).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        let real_soul = dir.path().join("real-soul.md");
        std::fs::write(&real_soul, "secret persona").unwrap();
        symlink(&real_soul, home.soul_file()).unwrap();
        assert!(matches!(
            load_startup_context(&home, &work, 100),
            Err(HermesError::Security(_))
        ));

        std::fs::remove_file(home.soul_file()).unwrap();
        symlink(dir.path().join("missing.md"), work.join("AGENTS.md")).unwrap();
        assert!(matches!(
            load_startup_context(&home, &work, 100),
            Err(HermesError::Security(_))
        ));
    }
}
