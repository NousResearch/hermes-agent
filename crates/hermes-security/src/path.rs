//! Workspace path confinement.
//!
//! [`PathPolicy`] pins a canonical workspace root and resolves every read or write
//! target inside it. Reads must canonicalize to a path that stays under the root, so
//! symlink chains pointing outside are refused; writes additionally reject `..`
//! components, refuse a symlink sitting at the target, and refuse symlinked parents
//! whose canonical location escapes the root.

use std::path::{Component, Path, PathBuf};

use hermes_core::HermesResult;

use crate::SecurityViolation;

/// Filesystem sandbox confining reads and writes to one canonical root directory.
#[derive(Debug, Clone)]
pub struct PathPolicy {
    root: PathBuf,
}

impl PathPolicy {
    /// Create a policy rooted at `root`, which must already exist.
    ///
    /// The root is canonicalized once so that later containment checks compare
    /// canonical absolute paths.
    pub fn new(root: impl Into<PathBuf>) -> HermesResult<Self> {
        let raw = root.into();
        let canonical = std::fs::canonicalize(&raw).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "workspace root '{}' cannot be canonicalized: {err}",
                raw.display()
            ))
        })?;
        Ok(Self { root: canonical })
    }

    /// The canonical workspace root every checked path must stay under.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve `path` for reading and return its canonical, confined form.
    ///
    /// Relative paths resolve against the root. The target must exist and its
    /// canonical form must stay under the root, which refuses symlinks (or symlink
    /// chains) that escape the workspace.
    pub fn check_read(&self, path: &Path) -> HermesResult<PathBuf> {
        let resolved = self.root.join(path);
        let canonical = std::fs::canonicalize(&resolved).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "read target '{}' cannot be resolved: {err}",
                resolved.display()
            ))
        })?;
        self.ensure_inside_root(&canonical)
    }

    /// Resolve `path` for writing and return its canonical, confined form.
    ///
    /// The path may name a not-yet-existing file: the nearest existing ancestor is
    /// canonicalized and the remaining tail is reattached. `..` components are
    /// rejected outright, a symlink sitting at the target is refused, and any parent
    /// (existing or dangling) whose canonical location escapes the root is refused.
    pub fn check_write(&self, path: &Path) -> HermesResult<PathBuf> {
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(SecurityViolation::PathEscape(format!(
                "write target '{}' must not contain '..' components",
                path.display()
            ))
            .into());
        }

        let resolved = self.root.join(path);
        // The target already exists.
        if let Ok(meta) = std::fs::symlink_metadata(&resolved) {
            if meta.file_type().is_symlink() {
                tracing::warn!(target = %resolved.display(), "write to symlink target refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            let canonical = std::fs::canonicalize(&resolved).map_err(|err| {
                SecurityViolation::PathEscape(format!(
                    "write target '{}' cannot be resolved: {err}",
                    resolved.display()
                ))
            })?;
            return self.ensure_inside_root(&canonical);
        }

        // The target does not exist yet (or a component is missing): anchor on the
        // nearest existing ancestor, then reattach the missing tail.
        let mut anchor = resolved.as_path();
        while !anchor.exists() {
            let Some(parent) = anchor.parent() else {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' has no existing ancestor",
                    resolved.display()
                ))
                .into());
            };
            anchor = parent;
        }
        let canonical_anchor = std::fs::canonicalize(anchor).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "ancestor '{}' of write target cannot be resolved: {err}",
                anchor.display()
            ))
        })?;
        let mut probe = self.ensure_inside_root(&canonical_anchor)?;
        let tail = resolved.strip_prefix(anchor).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "write tail extraction failed for '{}': {err}",
                resolved.display()
            ))
        })?;
        // Refuse symlinks hiding inside the not-yet-existing tail (e.g. dangling
        // links that would be followed on a later write).
        for component in tail.components() {
            probe.push(component);
            if let Ok(meta) = std::fs::symlink_metadata(&probe)
                && meta.file_type().is_symlink()
            {
                tracing::warn!(target = %probe.display(), "symlink in write path refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write path '{}' traverses a symlink",
                    probe.display()
                ))
                .into());
            }
        }
        Ok(probe)
    }

    /// Reject `candidate` unless it lies inside the canonical root.
    fn ensure_inside_root(&self, candidate: &Path) -> HermesResult<PathBuf> {
        if candidate.starts_with(&self.root) {
            return Ok(candidate.to_path_buf());
        }
        tracing::warn!(
            root = %self.root.display(),
            target = %candidate.display(),
            "path escapes workspace root"
        );
        Err(SecurityViolation::PathEscape(format!(
            "path '{}' escapes workspace root '{}'",
            candidate.display(),
            self.root.display()
        ))
        .into())
    }
}
