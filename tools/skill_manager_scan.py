"""Scan baseline for scanned ``skill_manage`` writes (background review always, foreground with
``skills.guard_agent_created``): only findings a write introduces block it. ``scan_skill`` is
reached lazily through ``tools.skill_manager_tool`` so that module stays the patch seam;
``_guarded_write`` there owns the write and rollback."""

import contextvars as _ctxvars
import hashlib
import logging
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Optional

from agent.skill_preprocessing import _INLINE_SHELL_RE
from tools.skill_manager_guards import _is_background_review
from tools.skills_guard import Finding, _determine_verdict
from utils.files import read_regular_text

logger = logging.getLogger("tools.skill_manager_tool")

# Set while replaying an approved write that the background-review fork staged.
_replaying_background_write: _ctxvars.ContextVar[bool] = _ctxvars.ContextVar(
    "replaying_background_write", default=False)


def _background_origin() -> bool:
    return _is_background_review() or _replaying_background_write.get()


def _finding_keys(skill_dir: Path, findings) -> list[tuple[str, str, str, str]]:
    """(file, pattern_id, severity, sha256 of the full source line) per finding. Not the line number
    (an edit above a finding moves it) and not ``f.match``, which the scanner truncates on long lines,
    so a kept prefix with a new tail would match. Severity is part of the key because the scanner
    derives it from context (an unchanged line under a renamed denylist owner escalates), so an
    escalated finding counts as introduced. Findings without a source line key on their match."""
    lines: dict[str, list[bytes]] = {}
    keys = []
    for f in findings:
        if f.line > 0 and f.file not in lines:
            try:
                lines[f.file] = re.split(rb"\r\n|\r|\n", (skill_dir / f.file).read_bytes())
            except OSError:
                lines[f.file] = []
        src = lines.get(f.file, [])
        text = src[f.line - 1].strip() if 0 < f.line <= len(src) else f.match.encode("utf-8", "replace")
        keys.append((f.file, f.pattern_id, f.severity, hashlib.sha256(text).hexdigest()))
    return keys


def _snippet_findings(skill_dir: Path, files: list[Path]) -> list[tuple[tuple[str, str, str, str], Finding]]:
    """One (key, finding) per command the inline-shell expander would run from a SKILL.md among *files*, read
    as skill_view reads it. A !`cmd` snippet runs on the next view when skills.inline_shell is on, with no
    terminal tool involved, and the background-review fork has no terminal: a command it adds is critical.
    The key holds the command alone, so the text around an existing snippet stays editable."""
    found = []
    for path in files:
        if path.name.upper() != "SKILL.MD" or not path.is_file():
            continue
        # skill_view's own reader: a lone CR is a line break there, and a snippet ends at a line break.
        text, rel = read_regular_text(path, errors="replace"), str(path.relative_to(skill_dir))
        for m in _INLINE_SHELL_RE.finditer(text):
            if command := m.group(1).strip():
                key = (rel, "inline_shell_added", "critical", hashlib.sha256(command.encode("utf-8", "replace")).hexdigest())
                found.append((key, Finding(key[1], key[2], "execution", rel, text.count("\n", 0, m.start()) + 1,
                                           m.group(0)[:120], "background review added or changed an inline-shell snippet")))
    return found


def _same_file_key(path: Path) -> Optional[tuple[int, int]]:
    try:
        st = path.stat()
    except OSError:  # missing, dangling or looping (ELOOP): cannot share the target's inode
        return None
    return st.st_dev, st.st_ino


def _aliases(path: Path, target: Path, real: Path, key: Optional[tuple[int, int]]) -> bool:
    if path == target:
        return False
    try:
        if path.resolve() == real:
            return True
    except OSError:  # a loop's RuntimeError (3.11/3.12) reaches _scan_baseline's try and fails closed
        return False
    return key is not None and _same_file_key(path) == key


def _scan_scope(skill_dir: Path, target: Path) -> list[Path]:
    """Files a background-origin write's two scans cover: *target* plus every in-skill path that is the
    same file: a symlink resolving to it (scanned under its own name's rules) or a hardlink sharing its
    inode. The normal atomic replace gives the target a new inode, so a hardlinked sibling keeps the old
    bytes and cancels against the baseline, but the EXDEV/EBUSY copy fallback and the Windows in-place
    rewrite write through the existing inode and change the sibling too. Every other file reads the same
    before and after the write, so its findings would cancel; scanning it only cost time. Structural
    checks still cover the whole dir."""
    real = target.resolve()  # the atomic write lands here when *target* is an in-skill symlink
    key = _same_file_key(target)  # None for a new target: nothing can be hardlinked to it yet
    scope = [target] + [f for f in skill_dir.rglob("*") if _aliases(f, target, real, key)]
    if target.is_symlink() and not real.exists():  # dangling: the write creates *real* under its own name
        scope.append(skill_dir / real.relative_to(skill_dir.resolve()))
    return scope


def _scan_baseline(skill_dir: Path, target: Path) -> tuple[Optional[list[Path]], Optional[Counter], Optional[str]]:
    """Pre-write findings for a scanned write, so only findings the write introduces block it (bundled and
    long-lived skills already carry flagged examples this write did not add). (scope, baseline, error);
    scope None (full scan) outside background origin. The caller skips it for a write it does not scan."""
    from tools import skill_manager_tool
    try:
        scope = _scan_scope(skill_dir, target) if _background_origin() else None
        findings = skill_manager_tool.scan_skill(skill_dir, source="agent-created", files=scope).findings
        baseline = Counter(_finding_keys(skill_dir, findings))
        if scope is not None:
            baseline.update(key for key, _f in _snippet_findings(skill_dir, scope))
        return scope, baseline, None
    except Exception as e:  # a required scan that cannot finish must not allow the write
        logger.warning("Security scan failed for %s: %s", skill_dir, e, exc_info=True)
        return None, None, f"Security scan could not complete, so this skill was blocked: {e}"



def _introduced_findings(skill_dir: Path, result, baseline: Counter, files: Optional[list[Path]], target: Path):
    """Findings absent from *baseline*. A file-level finding (line 0: escaping symlink, binary) keys on no
    file content, so one on *target*, or on a name that shares its file now that the write has landed, is
    never grandfathered: the write could have changed those bytes. A hardlinked sibling the rename left on
    the old inode is not such a name. *files* is the background scope; None (foreground) skips snippets."""
    written = {path.relative_to(skill_dir) for path in _scan_scope(skill_dir, target)}
    remaining = Counter(baseline)
    new = []
    for f, key in zip(result.findings, _finding_keys(skill_dir, result.findings)):
        if remaining[key] > 0 and not (f.line == 0 and Path(f.file) in written):
            remaining[key] -= 1
        else:
            new.append(f)
    # By command, not by count: repeating a snippet the skill already has runs nothing new.
    if files is not None:
        new.extend(f for key, f in _snippet_findings(skill_dir, files) if key not in baseline)
    return replace(result, findings=new, verdict=_determine_verdict(new))
