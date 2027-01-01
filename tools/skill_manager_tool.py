#!/usr/bin/env python3
"""Skill Manager Tool — agent-managed skill creation & editing.

Skills are the agent's procedural memory (narrow "how to do X"; MEMORY.md/USER.md are
broad, declarative). New skills land in ~/.hermes/skills/ (or ``skills.create_dir``);
existing skills (bundled, hub, user) are modified in place. Layout:
``<skills>/[category/]<skill>/SKILL.md`` + optional ``references/ templates/ scripts/ assets/``.
"""

from hermes_cli.skill_catalog import provenance

import contextvars as _ctxvars
import hashlib
import inspect
import json
from contextlib import ExitStack, suppress
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hermes_yaml as yaml
from cron import jobs as cron_jobs

from hermes_cli._subprocess_compat import harden_git_argv, workspace_git
from utils import atomic_write_text, is_truthy_value
from hermes_constants import get_default_hermes_root
from hermes_cli.config import cfg_get
from agent.skill_utils import (
    extract_skill_description,
    get_skill_create_dir,
    get_skill_desc_limit,
    is_excluded_skill_path,
    is_skill_description_truncated_for_prompt,
    iter_skill_index_files,
    may_declare_name,
    parse_frontmatter as _parse_frontmatter,
    SKILL_PROMPT_DESC_LIMIT)
from tools import skill_ledger, skill_provenance, skill_revocation, skill_usage
from tools.builtin.files.lint import LINTERS_INPROC
from tools.skill_manager_guards import (
    _background_review_delete_guard, _background_review_preflight, _background_review_read_before_write_guard,
    _containing_skills_root, _curator_consolidation_delete_guard, _is_path_redirect, _pinned_guard,
    _validate_delete_target, _is_background_review, _refusal as _err, background_review_digest,
    background_review_wrote, changed_since_staged, later_writes_follow, pin_staged_targets)
from tools.skill_manager_batch import (
    _PATCH_EITHER_OR, _PATCH_NEEDS_NEW_STRING, _PATCH_NEEDS_OLD_STRING, _op_shape_error,
    _batch_history, _provider_changed, _provider_claim, _skill_manage_batch, _stale_match_error)
from tools.skill_manager_scan import (
    _background_origin, _introduced_findings, _replaying_background_write, _scan_baseline)
from tools.skills_guard import scan_skill, should_allow_install, format_scan_report
from tools.skills_tool import _skills_dir
from tools.skill_usage import _held_locks, skill_file_lock
from utils.files import read_regular_text
from utils.path_safety import validate_within_dir

logger = logging.getLogger(__name__)


def _guard_agent_created_enabled() -> bool:
    """skills.guard_agent_created (default False): opt-in — terminal() runs the same code ungated."""
    try:
        from hermes_cli.config import load_config
        return is_truthy_value(cfg_get(load_config(), "skills", "guard_agent_created"), default=False)
    except Exception:
        return False


def _scan_required() -> bool:
    """Opt-in for foreground writes, always on for the background-review fork: the fork's whitelist
    is memory+skills, so the terminal() rationale for the opt-in does not apply to it."""
    return _guard_agent_created_enabled() or _background_origin()


def _security_scan_skill(skill_dir: Path, baseline: Optional[Counter] = None,
                         files: Optional[list[Path]] = None) -> Optional[str]:
    """Post-write scan; error string if blocked, else None. An "ask" verdict
    (dangerous findings) is surfaced as an error so the agent can retry without them.
    With a *baseline* (taken over *files*), only findings absent from it count."""
    if not _scan_required():
        return None
    try:
        result = scan_skill(skill_dir, source="agent-created", files=files)
        if baseline is not None and files is not None:
            result = _introduced_findings(skill_dir, result, baseline, files)
        allowed, reason = should_allow_install(result)
        if allowed is None:
            logger.warning("Agent-created skill blocked (dangerous findings): %s", reason)
        if allowed is not True:
            return f"Security scan blocked this skill ({reason}):\n{format_scan_report(result)}"
    except Exception as e:  # a required scan that cannot finish must not allow the write
        logger.warning("Security scan failed for %s: %s", skill_dir, e, exc_info=True)
        return f"Security scan could not complete, so this skill was blocked: {e}"
    return None


def _skill_lock_path(name: str) -> Path:
    """Per-skill lock file under ``<skills>/.locks/`` (same idiom as the usage ledger's
    ``.usage.json.lock``), never inside the skill dir so delete/recreate cannot unlink it under a
    waiting writer. Keyed by a digest of the basename so ``foo`` and ``category/foo`` share one
    lock and no name can hit a filesystem limit (callers validate the basename first)."""
    digest = hashlib.sha256(Path(name).name.encode("utf-8", "surrogatepass")).hexdigest()
    return _skills_dir() / ".locks" / f"{digest}.lock"


def _skill_target_lock_path(name: str) -> Optional[Path]:
    """Lock keyed on an existing skill dir's real path under the shared Hermes root, so profiles
    whose skills roots symlink one shared skill serialize on it. None for a not-yet-created skill."""
    try:
        found = _find_skill(name) or _orphan_to_restore(name, "write_file", "SKILL.md")
        real = os.path.normcase(os.path.realpath(found["path"])) if found else None
    except (OSError, ValueError):
        return None
    if real is None:
        return None
    digest = hashlib.sha256(real.encode("utf-8", "surrogatepass")).hexdigest()
    return get_default_hermes_root() / "skills" / ".locks" / "targets" / f"{digest}.lock"


def _skill_mutation_lock(name: str):
    """Exclusive lock held across one skill's whole read-modify-write; thread-re-entrant."""
    return _skill_mutation_locks([name])


def _skill_mutation_locks(names):
    """Every lock of an atomic batch: name locks, then resolved-target locks, each in one stable
    path order (deadlock-free across batches). A re-entered name lock means an outer frame (the
    batch) already holds this skill's target lock, so it is not looked up again."""
    held = getattr(_held_locks, "paths", set())
    name_locks = {n: _skill_lock_path(n) for n in names}
    targets = {t for n, p in name_locks.items() if p not in held and (t := _skill_target_lock_path(n))}
    stack = ExitStack()
    for lock_path in [*sorted(set(name_locks.values())), *sorted(targets)]:
        stack.enter_context(skill_file_lock(lock_path))
    return stack


MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
MAX_SKILL_CONTENT_CHARS = 100_000   # ~36k tokens at 2.75 chars/token
MAX_SKILL_FILE_BYTES = 1_048_576    # 1 MiB per supporting file
VALID_NAME_RE = re.compile(r'^[a-z0-9][a-z0-9._-]*$')  # filesystem-safe, URL-friendly
ALLOWED_SUBDIRS = {"references", "templates", "scripts", "assets"}  # for write_file/remove_file
_FRONTMATTER_END_RE = re.compile(r'\n---\s*\n')
_NAME_RULE = "Use lowercase letters, numbers, hyphens, dots, and underscores."


# --- Validation helpers -------------------------------------------------------

def _check_identifier(value: str, label: str, invalid: str) -> Optional[str]:
    if len(value) > MAX_NAME_LENGTH:
        return f"{label} exceeds {MAX_NAME_LENGTH} characters."
    return None if VALID_NAME_RE.match(value) else invalid


def _validate_name(name: str) -> Optional[str]:
    if not name:
        return "Skill name is required."
    return _check_identifier(
        name, "Skill name", f"Invalid skill name '{name}'. {_NAME_RULE} Must start with a letter or digit.")


def _validate_category(category: Optional[str]) -> Optional[str]:
    if category is None or (isinstance(category, str) and not category.strip()):
        return None
    if not isinstance(category, str):
        return "Category must be a string."
    category = category.strip()
    invalid = (f"Invalid category '{category}'. {_NAME_RULE} "
               "Categories must be a single directory name.")
    if "/" in category or "\\" in category:
        return invalid
    return _check_identifier(category, "Category", invalid)


def _validate_frontmatter(content: str) -> Optional[str]:
    """Validate frontmatter (name + description) and a non-empty body."""
    if not content.strip():
        return "Content cannot be empty."
    content = content.lstrip("\ufeff")  # tolerate a Windows UTF-8 BOM
    if not content.startswith("---"):
        return "SKILL.md must start with YAML frontmatter (---). See existing skills for format."
    end_match = _FRONTMATTER_END_RE.search(content[3:])
    if not end_match:
        return "SKILL.md frontmatter is not closed. Ensure you have a closing '---' line."
    try:
        parsed = yaml.safe_load(content[3:end_match.start() + 3])
    except yaml.YAMLError as e:
        return f"YAML frontmatter parse error: {e}"
    if not isinstance(parsed, dict):
        return "Frontmatter must be a YAML mapping (key: value pairs)."
    for field in ("name", "description"):
        if field not in parsed:
            return f"Frontmatter must include '{field}' field."
    desc = str(parsed["description"])
    if len(desc) > MAX_DESCRIPTION_LENGTH:
        return f"Description exceeds {MAX_DESCRIPTION_LENGTH} characters."
    if not content[end_match.end() + 3:].strip():
        return "SKILL.md must have content after the frontmatter (instructions, procedures, etc.)."
    return None


def _description_budget_error(content: str, before: Optional[str] = None) -> Optional[str]:
    """A description written by this call (a create, or an edit/patch that changes it from the one in
    ``before``) must fit get_skill_desc_limit(), the width the skill index shows. An unchanged legacy
    over-limit description stays editable: a body patch must not be blocked by an old frontmatter."""
    desc = _description_of(content) or ""
    limit = get_skill_desc_limit()
    if len(desc) <= limit or (before is not None and desc == _description_of(before)):
        return None
    return (
        f"Description is {len(desc)} chars; a skill description must fit the "
        f"{limit}-char skill index (one sentence, trigger first, ends with a "
        f"period, without repeating the category name). The index clips anything longer. "
        f"Move detail into the skill body.")


def _validate_content_size(content: str, label: str = "SKILL.md") -> Optional[str]:
    if len(content) > MAX_SKILL_CONTENT_CHARS:
        return (
            f"{label} content is {len(content):,} characters (limit: {MAX_SKILL_CONTENT_CHARS:,}). "
            f"Consider splitting into a smaller SKILL.md with supporting files in references/ "
            f"or templates/.")
    return None


def _description_of(content: Optional[str]) -> Optional[str]:
    """Normalized frontmatter description of a SKILL.md text; None when absent or unparseable."""
    with suppress(Exception):
        return str(_parse_frontmatter(content or "")[0]["description"]).strip().strip("'\"")
    return None


def _description_preview(content: str) -> str:
    """First 120 chars of the frontmatter description; '' on any failure."""
    with suppress(Exception):
        fm_end = _FRONTMATTER_END_RE.search(content[3:])
        if fm_end:
            return str(yaml.safe_load(content[3:fm_end.start() + 3]).get("description", ""))[:120]
    return ""


def _skill_create_base() -> Path:
    """Root for new skills: ``skills.create_dir`` when set, else the local skills dir."""
    try:
        return get_skill_create_dir() or _skills_dir()
    except Exception:
        logger.debug("skills.create_dir lookup failed", exc_info=True)
        return _skills_dir()


def _resolve_skill_dir(name: str, category: str | None = None) -> Path:
    """New-skill dir; honors ``skills.create_dir`` (e.g. a shared fleet dir)."""
    return _skill_create_base() / (category or "") / name


def _iter_skill_dirs(root: Path):
    """Skill dirs under *root* using the index's own walk so symlinked skills stay editable."""
    for skill_md in iter_skill_index_files(root, "SKILL.md"):
        if not is_excluded_skill_path(skill_md):
            yield skill_md.parent


def _read_frontmatter_name(skill_md: Path, wanted: Optional[str] = None) -> Optional[str]:
    """Read a SKILL.md's frontmatter ``name:`` — the name skills_list displays.

    Fail-quiet on unreadable files: the fallback lookup in ``_find_skill``
    must never break the directory-name match, and an unreadable SKILL.md
    simply has no second name to offer. The value is truncated with the
    same ``MAX_NAME_LENGTH`` budget skills_list applies when displaying it.
    With ``wanted``, a header that cannot declare that name is None without a YAML parse.
    """
    try:
        content = read_regular_text(skill_md, errors="replace")
        return None if wanted is not None and not may_declare_name(content[:4000], wanted) else _frontmatter_name(content)
    except OSError:
        logger.debug("frontmatter read failed for %s", skill_md, exc_info=True)
        return None


def _frontmatter_name(content: str) -> Optional[str]:
    name = _parse_frontmatter(content[:4000])[0].get("name")
    if isinstance(name, str):
        return name[:MAX_NAME_LENGTH]
    return None


def _find_skill(name: str, labels: Optional[dict[Path, Optional[str]]] = None) -> Optional[dict[str, Any]]:
    """Find a skill (local skills dir, then skills.external_dirs) -> ``{"path": Path}`` | None.

    Accepts the bare dir name (``axolotl``; matches category-nested skills too) and the
    categorized relative path (``mlops/axolotl``) — the two forms skill_view resolves. The
    categorized form matches RELATIVE to the local root only (relative_to raises for external dirs).

    As a last resort the frontmatter ``name:`` is matched too, so the name ``skills list``
    and the dashboard display (frontmatter name wins over the directory name there)
    resolves everywhere instead of failing with a misleading "not found in active
    profile" error when the two names diverge. Directory-name matches keep priority —
    a frontmatter match is only considered after the whole scan found no
    directory/categorized match, so one skill's frontmatter cannot shadow another
    skill's directory. A display name held by two or more distinct skills resolves to
    nothing: like skill_view's same-tier collision refusal, refusing to guess beats
    silently mutating the wrong skill; the directory name still resolves.

    ``labels`` (batch preflight) gives folders the display name earlier ops will leave them,
    including folders those ops have yet to create."""
    from agent.skill_utils import get_all_skills_dirs
    local_root = None
    if "/" in name or "\\" in name:
        try:
            local_root = _skills_dir().resolve()
        except OSError:
            logger.debug(
                "skills dir resolve failed; categorized lookups fall back to the unresolved path",
                exc_info=True)
            local_root = _skills_dir()
    scanned: list[Path] = []
    for skills_dir in get_all_skills_dirs():
        if not skills_dir.exists():
            continue
        is_local = False
        if local_root is not None:
            try:
                is_local = skills_dir.resolve() == local_root
            except OSError:
                is_local = skills_dir == local_root
        planned = (d for d in labels or () if d.is_relative_to(skills_dir) and not (d / "SKILL.md").exists())
        for skill_dir in chain(_iter_skill_dirs(skills_dir), planned):
            if skill_dir.name == name:
                return {"path": skill_dir}
            if local_root is not None and (
                (is_local and skill_dir.relative_to(skills_dir).as_posix() == name)
                or ((resolved := skill_dir.resolve()).is_relative_to(local_root)
                    and resolved.relative_to(local_root).as_posix() == name)  # POSIX form
            ):
                return {"path": skill_dir}
            scanned.append(skill_dir)
    # Frontmatter is read only once no directory matched: one skill_manage call resolves its target
    # several times, and each lookup used to parse the header of every skill walked before it.
    display_matches: list[Path] = []
    seen_display: set = set()
    for skill_dir in scanned:
        if (labels[skill_dir] if labels and skill_dir in labels
                else _read_frontmatter_name(skill_dir / "SKILL.md", name)) == name:
            key = skill_dir / "SKILL.md"
            with suppress(Exception):
                key = key.resolve()
            if key not in seen_display:
                seen_display.add(key)
                display_matches.append(skill_dir)
    if len(display_matches) == 1:
        return {"path": display_matches[0]}
    if display_matches:
        logger.warning(
            "Skill display name '%s' is ambiguous (%d skills claim it: %s) — refusing to guess; "
            "resolve it by directory name instead",
            name, len(display_matches), "; ".join(str(p) for p in display_matches))
    return None


def _find_skill_in_other_profiles(name: str) -> list[tuple[str, Path]]:
    """``(profile, skill_dir)`` pairs for OTHER profiles holding ``name`` (so the not-found
    error can explain a wrong-profile mistake). Fail-quiet."""
    matches: list[tuple[str, Path]] = []
    try:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root()
    except Exception:
        return matches
    _active = _skills_dir()
    active_dir = _active.resolve() if _active.exists() else _active
    # Every profile's skills dir EXCEPT the active one (already searched). A candidate whose
    # path cannot be resolved is skipped (not a fatal error); is_dir() checks stay unguarded.
    candidates: list[tuple[str, Path]] = []
    with suppress(OSError, RuntimeError):
        if (root / "skills").resolve() != active_dir:
            candidates.append(("default", root / "skills"))
    if (root / "profiles").is_dir():
        with suppress(OSError):
            for entry in (root / "profiles").iterdir():
                if not entry.is_dir():
                    continue
                try:
                    if (entry / "skills").resolve() == active_dir:
                        continue
                except (OSError, RuntimeError):
                    continue
                candidates.append((entry.name, entry / "skills"))
    for profile_name, skills_dir in candidates:
        if not skills_dir.is_dir():
            continue
        with suppress(OSError):
            hit = next((d for d in _iter_skill_dirs(skills_dir) if d.name == name), None)
            if hit is not None:
                matches.append((profile_name, hit))  # one match per profile is enough
    return matches


def _skill_not_found_error(name: str, suffix: str = "") -> str:
    """Not-found error naming other profiles that hold the skill, plus ``suffix``."""
    from agent.file_safety import _resolve_active_profile_name
    base = f"Skill '{name}' not found in active profile '{_resolve_active_profile_name()}'."
    others = _find_skill_in_other_profiles(name)
    if len(others) == 1:
        other_profile, other_path = others[0]
        base += (
            f" A skill by that name exists in profile '{other_profile}' ({other_path}). To edit "
            f"it, switch profiles (`hermes -p {other_profile}`) or edit the file directly "
            f"(file tools / terminal).")
    elif others:
        names = ", ".join(f"'{p}'" for p, _ in others)
        base += (
            f" Skills by that name exist in other profiles: {names}. Switch profiles (`hermes -p "
            f"<name>`) to edit there, or edit the files directly (file tools / terminal).")
    else:
        base += " Use skills_list() to see available skills."
    return base + suffix


def _validate_file_path(file_path: str, *, writing: bool = True) -> Optional[str]:
    """Validate a write_file/remove_file path: under an allowed subdir, no escape. A write never lands the
    catalog marker's name anywhere in the skill (``provenance._is_catalog_marker``, the hub strip's own
    predicate): only a catalog provider writes that file. ``remove_file`` may still clear one that arrived
    by hand (a plugin tree copied under ``templates/``), which is an ordinary file below the skill root."""
    from utils.path_safety import has_traversal_component
    if not file_path:
        return "file_path is required."
    parts = Path(file_path).parts
    # Traversal first, so the SKILL.md exception is unreachable by a traversal-laden path.
    if has_traversal_component(file_path):
        return "Path traversal ('..') is not allowed."
    if writing and provenance._is_catalog_marker(file_path):
        return (f"'{provenance.MARKER}' is the skill catalog marker; only a catalog provider writes it, so no "
                f"path part may carry that name. Got: '{file_path}'")
    # SKILL.md lives at the skill root; accept 'SKILL.md' and '<skill>/SKILL.md'.
    if parts and parts[-1] == "SKILL.md" and len(parts) in (1, 2):
        return None
    if not parts or parts[0] not in ALLOWED_SUBDIRS:
        allowed = ", ".join(sorted(ALLOWED_SUBDIRS))
        return f"File must be under one of: {allowed}. Got: '{file_path}'"
    if len(parts) < 2:
        return f"Provide a file path, not just a directory. Example: '{parts[0]}/myfile.md'"
    return None


def _resolve_supporting_file(skill_dir: Path, file_path: str, *, writing: bool = True):
    """Validate ``file_path`` and resolve it inside ``skill_dir``
    -> ``(target, None)`` | ``(None, error_dict)``."""
    target = skill_dir / (file_path or "")
    err = _validate_file_path(file_path, writing=writing) or validate_within_dir(target, skill_dir)
    return (None, _err(err)) if err else (target, None)


def _locate_for_write(name: str, action: str, not_found_suffix: str = ""):
    """Find the skill; a delete also runs the background-review delete guard -> ``(skill_dir, None)``
    | ``(None, error_dict)``."""
    existing = _find_skill(name)
    if not existing:
        return None, _err(_skill_not_found_error(name, not_found_suffix))
    skill_dir = existing["path"]
    guard = _background_review_delete_guard(name, skill_dir) if action == "delete" else None
    return (None, guard) if guard else (skill_dir, None)


def _guarded_write(name: str, skill_dir: Path, target: Path, action: str, label: str,
                   content: str) -> Optional[dict[str, Any]]:
    """Read-before-write guard (existing targets only), the description budget for the root SKILL.md
    (whichever action and file_path reach it), atomic write, then the security scan; a blocked scan
    restores the original (or unlinks a new file). Error dict or None."""
    original = None
    seen = background_review_digest(target)
    if target.exists():
        # A targeted patch passed this guard with its old_string, which only _patch_skill has.
        if action != "patch" and (
                read_guard := _background_review_read_before_write_guard(name, target, action, label)):
            return read_guard
        original = target.read_text(encoding="utf-8-sig")
    if target == skill_dir / "SKILL.md" and (err := _description_budget_error(content, before=original)):
        return _err(err)
    scope, baseline, scan_error = _scan_baseline(skill_dir, target)
    if scan_error:
        return _err(scan_error)
    from hermes_constants import mkdir_under_hermes_home
    try:
        with skill_file_lock(provenance.lock_path()):
            provenance.refuse(skill_dir, target, name=name if action == 'create' else None)
            mkdir_under_hermes_home(target.parent)
            claim = _provider_claim(skill_dir)
            atomic_write_text(target, content, preserve_mode=True, create_mode=0o644)
    except provenance.CatalogError as exc:
        return _err(str(exc))
    scan_error = _security_scan_skill(skill_dir, baseline, scope)
    if not scan_error:
        background_review_wrote(target, seen)
        return None
    try:
        with skill_file_lock(provenance.lock_path()):
            # Edit permission on a new provider publication cannot authorize restoring old bytes.
            if _provider_changed(claim, skill_dir):
                return _err(f"{scan_error}\nSkipped restore: provider ownership changed during the scan.")
            provenance.refuse(skill_dir, target)
            if original is not None:
                atomic_write_text(target, original, preserve_mode=True)
            else:  # a dangling symlink's write created its destination: remove that, keep the link
                target.resolve().unlink(missing_ok=True)
    except provenance.CatalogError as exc:
        # Preserve the new owner’s files and let the batch undo its earlier operations.
        return _err(str(exc))
    return _err(scan_error)


def _add_description_prompt_preview(result: dict[str, Any], content: str) -> dict[str, Any]:
    fm, _ = _parse_frontmatter(content)
    limit = get_skill_desc_limit()
    if is_skill_description_truncated_for_prompt(fm, limit=limit):
        result["system_prompt_preview"] = (
            f"System prompt will show: \"{extract_skill_description(fm, limit=limit)}\" — shorten the "
            f"description to {limit} chars so the index shows all of it.")
    return result


def _attach_lint_findings(result: dict[str, Any], skill_md: Path, before: Optional[str] = None) -> None:
    """Attach ADVISORY authoring findings (hard rejects already ran in _validate_frontmatter).
    With ``before`` (the pre-write content) only rules the write INTRODUCED are attached, so a
    patch reports the line it crossed rather than re-listing the skill's standing findings."""
    try:
        from tools.skill_linter import lint_content, lint_skill  # local import: optional path
        findings = lint_skill(skill_md)
        if before is not None:
            standing = {f.rule for f in lint_content(before, skill_dir=skill_md.parent)}
            findings = [f for f in findings if f.rule not in standing]
    except Exception:
        findings = None
    if not findings:
        return
    result["lint_warnings"] = [
        {"severity": f.severity, "rule": f.rule, "message": f.message} for f in findings]
    result["lint_hint"] = (
        "The write succeeded. These are advisory authoring-convention findings (not blockers) "
        "— fix them with skill_manage(action='patch') to match Hermes skill standards.")


def _attach_syntax_error(result: dict[str, Any], file_path: str, content: str) -> None:
    """Tell the author when the ``scripts/*.py`` helper just saved does not compile. Advisory: the write
    stands and the script is never run. Only ``scripts/``: a ``templates/`` file may hold placeholders."""
    path = Path(file_path)
    if path.parts[0] != "scripts" or path.suffix.lower() != ".py":
        return
    ok, error = LINTERS_INPROC[".py"](content)
    if not ok:
        result["syntax_error"] = (
            f"{file_path} was saved, but Python {sys.version_info.major}.{sys.version_info.minor} cannot compile "
            f"it: {error}. Fix it with skill_manage(action='patch') before relying on this script.")


def _clip(text: str, n: int, ellipsis: str) -> str:
    return text[:n] + (ellipsis if len(text) > n else "")


# --- Core actions -------------------------------------------------------------

def _create_skill(name: str, content: str, category: str | None = None) -> dict[str, Any]:
    if err := (_validate_name(name) or _validate_category(category)
               or _validate_frontmatter(content) or _validate_content_size(content)):
        return _err(err)
    if existing := _find_skill(name):
        return _err(f"A skill named '{name}' already exists at {existing['path']}.")
    skill_dir = _resolve_skill_dir(name, category)
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(skill_dir.parent)
    try:
        skill_dir.mkdir(exist_ok=False)
    except FileExistsError:
        # mkdir raised EEXIST for a file, symlink (live or dangling) or dir alike; only an EMPTY
        # real directory (leftover of an earlier create whose SKILL.md write failed) may be used.
        # Anything else — or anything unstat-able/unlistable — is someone else's: never adopt.
        try:
            usable = (not _is_path_redirect(skill_dir) and skill_dir.is_dir()
                      and not any(skill_dir.iterdir()))
        except OSError:  # permissions / ACL
            usable = False
        if not usable:
            return _err(f"Cannot create skill '{name}': {skill_dir} already exists (not an empty "
                        "directory, or unreadable). Choose another name, or move/remove that path and retry. "
                        "If it is this skill's own folder missing its SKILL.md, restore it with "
                        "action='write_file', file_path='SKILL.md'.")
    skill_md = skill_dir / "SKILL.md"
    if guard := _guarded_write(name, skill_dir, skill_md, "create", "SKILL.md", content):
        with suppress(OSError):  # rmdir, not rmtree: only an empty dir goes, anything foreign stays
            skill_dir.rmdir()
        return guard
    root = _skills_dir()  # display relative under the profile dir; absolute under skills.create_dir
    display = skill_dir.relative_to(root) if skill_dir.is_relative_to(root) else skill_dir
    result = {
        "success": True, "message": f"Skill '{name}' created.", "path": str(display),
        "skill_md": str(skill_md), "_change": {"description": _description_preview(content)},
        **({"category": category} if category else {}),
        "hint": "To add reference files, templates, or scripts, use "
                f"skill_manage(action='write_file', name='{name}', file_path='references/example.md', "
                "file_content='...')"}
    _attach_lint_findings(_add_description_prompt_preview(result, content), skill_md)
    return result


def _edit_skill(name: str, content: str, *, skill_dir: Optional[Path] = None) -> dict[str, Any]:
    """Replace the SKILL.md of any existing skill (full rewrite)."""
    if err := _validate_frontmatter(content) or _validate_content_size(content):
        return _err(err)
    if skill_dir is None:
        skill_dir, guard = _locate_for_write(name, "edit")
        if guard:
            return guard
        if skill_dir is None:
            return _err(_skill_not_found_error(name))
    # SKILL.md always exists here (_find_skill or a verified catalog entry), so a blocked scan restores it.
    if guard := _guarded_write(name, skill_dir, skill_dir / "SKILL.md", "edit", "SKILL.md", content):
        return guard
    result = {
        "success": True, "message": f"Skill '{name}' updated (full rewrite).",
        "path": str(skill_dir), "_change": {"description": _description_preview(content)}}
    return _add_description_prompt_preview(result, content)


def _patch_skill(name: str, old_string: str, new_string: str, file_path: str | None = None,
                 replace_all: bool = False) -> dict[str, Any]:
    """Targeted find-and-replace in SKILL.md (default) or a supporting file; unique match unless replace_all."""
    if not old_string:
        return _err(_PATCH_NEEDS_OLD_STRING)
    if new_string is None:
        return _err(_PATCH_NEEDS_NEW_STRING)
    # No old_string == new_string guard here: fuzzy_find_and_replace rejects that with a
    # richer error (file_preview) this layer cannot produce.
    skill_dir, guard = _locate_for_write(name, "patch")
    if guard:
        return guard
    target_label = file_path or "SKILL.md"
    if file_path:
        target, err = _resolve_supporting_file(skill_dir, file_path)
        if err:
            return err
    else:
        target = skill_dir / "SKILL.md"
    if not target.exists():
        return _err(f"File not found: {target.relative_to(skill_dir)}")
    if read_guard := _background_review_read_before_write_guard(name, target, "patch", target_label, old_string):
        return read_guard
    content = target.read_text(encoding="utf-8-sig")

    # Use the same fuzzy matching engine as the file patch tool.
    from tools.builtin.files.fuzzy import fuzzy_find_and_replace
    correction_notes = []
    new_content, match_count, strategy, match_error = fuzzy_find_and_replace(
        content, old_string, new_string, replace_all, correction_notes=correction_notes)
    batch = _batch_history.get()
    history = [] if batch is None else batch.setdefault(os.path.realpath(target), [])
    if not match_error and (stale := _stale_match_error(history, content, old_string, strategy)):
        return _err(stale) | {"file_preview": _clip(content, 500, "...")}
    if match_error:
        with suppress(Exception):
            from tools.builtin.files.fuzzy import format_no_match_hint
            match_error += format_no_match_hint(match_error, match_count, old_string, content)
        return _err(match_error) | {"file_preview": _clip(content, 500, "...")}
    if err := _validate_content_size(new_content, label=target_label):
        return _err(err)
    if not file_path and (err := _validate_frontmatter(new_content)):
        return _err(f"Patch would break SKILL.md structure: {err}")
    if guard := _guarded_write(name, skill_dir, target, "patch", target_label, new_content):
        return guard
    history.append(content)
    result = {
        "success": True,
        "message": f"Patched {target_label} in skill '{name}' ({match_count} replacement{'s' if match_count > 1 else ''}).",
        "_change": {"old": _clip(old_string, 200, "…"), "new": _clip(new_string, 200, "…")}}
    if correction_notes:
        result["note"] = "\n".join(correction_notes)
    # SKILL.md grows by patches, not by creates: surface findings on the patch that crosses a line
    # (oversized-body, incident-log-shape) — a clean patch attaches nothing and stays quiet.
    if not file_path:
        _attach_lint_findings(result, target, before=content)
    else:
        _attach_syntax_error(result, file_path, new_content)
    return result


def _delete_skill(name: str, absorbed_into: Optional[str] = None) -> dict[str, Any]:
    """Delete a skill. ``absorbed_into``: None = undeclared (legacy, accepted); "" = explicit prune;
    "<skill>" = absorbed into that umbrella, which must exist (so the model can't claim one)."""
    skill_dir, guard = _locate_for_write(name, "delete")
    if guard := guard or _curator_consolidation_delete_guard(name, absorbed_into):
        return guard
    if pinned_err := _pinned_guard(name):
        return _err(pinned_err)
    absorbed_target = absorbed_into.strip() if isinstance(absorbed_into, str) else ""
    if absorbed_target:
        if absorbed_target == name:
            return _err(f"absorbed_into='{absorbed_target}' cannot equal the skill being deleted.")
        if not _find_skill(absorbed_target):
            return _err(f"absorbed_into='{absorbed_target}' does not exist. "
                        f"Create or patch the umbrella skill first, then retry the delete.")
    skills_root = _containing_skills_root(skill_dir)
    if unsafe := _validate_delete_target(skill_dir):  # defense-in-depth before rmtree
        return _err(unsafe)
    # Curator consolidations must be RECOVERABLE (`hermes curator restore`): archive instead
    # of rmtree. Foreground deletes keep hard-delete semantics.
    absorbed_note = f" Content absorbed into '{absorbed_target}'." if absorbed_target else ""
    if _is_background_review():
        try:
            from tools.skill_usage import archive_skill
            ok, archive_msg = archive_skill(name)
        except Exception as e:
            return _err(f"failed to archive '{name}': {e}")
        if not ok:
            return _err(archive_msg)
        return {"success": True,
                "message": f"Skill '{name}' archived ({archive_msg}).{absorbed_note}",
                "_archived": True}
    if (owner := skill_revocation.market_owner(skill_dir)) is None:
        return _hard_delete(name, skill_dir, skills_root, absorbed_note)
    from hermes_cli.marketplace import ownership  # health: allow PLC0415 -- only Marketplace profiles have a receipt
    try:
        with ownership.writer_lock(owner):
            result = _hard_delete(name, skill_dir, skills_root, absorbed_note)
            if result["success"]:
                try:
                    ownership.release_skill(owner, skill_dir)
                except (OSError, ValueError):  # the skill is gone either way; a damaged receipt stays as it is
                    logger.warning("Could not record that shipped skill %s was deleted", name, exc_info=True)
            return result
    except (OSError, ownership.LifecycleError) as exc:
        return _err(f"Could not delete '{name}': {exc}")


def _hard_delete(name: str, skill_dir: Path, skills_root: Path, absorbed_note: str) -> dict[str, Any]:
    try:
        with skill_file_lock(provenance.lock_path()):
            provenance.refuse(skill_dir)
            try:
                shutil.rmtree(skill_dir)
            except OSError as exc:
                return _err(f"Delete of '{name}' did not finish ({exc}). Some of its files may already be "
                            f"gone; inspect {skill_dir} before retrying.")
            _rmdir_if_empty(skill_dir.parent, skills_root)  # empty category dir, never the root
    except provenance.CatalogError as exc:
        return _err(str(exc))
    return {"success": True, "message": f"Skill '{name}' deleted.{absorbed_note}"}


def _rmdir_if_empty(parent: Path, stop: Path) -> None:
    with suppress(OSError):  # tidy-up after a removal that already happened: never report it as failed
        if parent != stop and parent.exists() and not any(parent.iterdir()):
            parent.rmdir()


def _find_orphan_skill_dir(name: str) -> tuple[Optional[Path], Optional[str]]:
    """Resolve a missing SKILL.md only for explicit write_file resurrection.

    Do not scan bundled/external roots or guess between same-name orphans.
    """
    parts = name.replace("\\", "/").split("/")
    if not 1 <= len(parts) <= 2 or any(not VALID_NAME_RE.fullmatch(p) for p in parts):
        return None, None
    roots = [_skills_dir()]
    try:
        create_root = get_skill_create_dir()
        if create_root and create_root not in roots:
            roots.append(create_root)
    except Exception:
        logger.debug("skills.create_dir lookup failed", exc_info=True)

    matches = []
    for root in roots:
        candidates = ([root.joinpath(*parts)] if len(parts) == 2 else
                      [root / parts[0], *root.glob(f"*/{parts[0]}")])
        for candidate in candidates:
            target = candidate / "SKILL.md"
            if (candidate.is_dir() and not _is_path_redirect(candidate)
                    and (candidate.parent == root or not (  # a category: a real folder that is no skill itself
                        _is_path_redirect(candidate.parent) or (candidate.parent / "SKILL.md").exists()
                        or candidate.name in ALLOWED_SUBDIRS))
                    and not _is_path_redirect(target) and not target.exists()
                    and not is_excluded_skill_path(target) and candidate not in matches
                    and not any(iter_skill_index_files(candidate, "SKILL.md"))  # live skills = category
                    # Top level, described or with folders no skill has: a category, its skills all orphans.
                    and not (candidate.parent == root and any(
                        child.name == "DESCRIPTION.md" or child.is_dir() and child.name not in ALLOWED_SUBDIRS
                        for child in candidate.iterdir()))):
                matches.append(candidate)
    if len(matches) > 1:
        return None, f"Multiple orphan directories match '{name}'; use '<category>/<name>'."
    return (matches[0], None) if matches else (None, None)


def _orphan_to_restore(name: str, action: str, file_path: Optional[str]) -> Optional[dict[str, Any]]:
    """``_find_skill``'s answer for the folder a SKILL.md ``write_file`` would restore, so the locks, the batch
    copy and the ledger cover the files already in it."""
    orphan = _find_orphan_skill_dir(name)[0] if action == "write_file" and file_path == "SKILL.md" else None
    return {"path": orphan} if orphan else None


def _write_file(name: str, file_path: str, file_content: str) -> dict[str, Any]:
    """Add or overwrite a supporting file within any skill directory."""
    if err := _validate_file_path(file_path):
        return _err(err)
    if not file_content and file_content != "":
        return _err("file_content is required.")
    if (content_bytes := len(file_content.encode("utf-8"))) > MAX_SKILL_FILE_BYTES:
        return _err(f"File content is {content_bytes:,} bytes (limit: {MAX_SKILL_FILE_BYTES:,} "
                    f"bytes / 1 MiB). Consider splitting into smaller files.")
    if err := _validate_content_size(file_content, label=file_path):
        return _err(err)
    skill_dir, guard = _locate_for_write(name, "write_file", " Create it first with action='create'.")
    if guard and file_path == "SKILL.md":
        orphan, orphan_error = _find_orphan_skill_dir(name)
        if orphan_error:
            return _err(orphan_error)
        if orphan is not None:
            if err := _validate_frontmatter(file_content):
                return _err(err)
            skill_dir, guard = orphan, None
    if guard:
        return guard
    target, err = _resolve_supporting_file(skill_dir, file_path)
    if guard := err or _guarded_write(name, skill_dir, target, "write_file", file_path, file_content):
        return guard
    result = {"success": True, "message": f"File '{file_path}' written to skill '{name}'.", "path": str(target)}
    # references/ is where per-session hoarding shows up; surface the sprawl finding on the write
    # that crosses the line so the review fork sees it in the same turn.
    if file_path.startswith("references/") and (skill_dir / "SKILL.md").exists():
        _attach_lint_findings(result, skill_dir / "SKILL.md")
    _attach_syntax_error(result, file_path, file_content)
    return result


def _remove_file(name: str, file_path: str) -> dict[str, Any]:
    """Remove a supporting file from any skill directory."""
    if err := _validate_file_path(file_path, writing=False):
        return _err(err)
    skill_dir, guard = _locate_for_write(name, "remove_file")
    if guard:
        return guard
    target, err = _resolve_supporting_file(skill_dir, file_path, writing=False)
    if err:
        return err
    if not target.exists():  # list what IS there so the model can pick the right path
        available = [  # only what is inside the skill: a subdir linked elsewhere holds another place's names
            str(f.relative_to(skill_dir)) for subdir in ALLOWED_SUBDIRS
            if (skill_dir / subdir).exists() and not validate_within_dir(skill_dir / subdir, skill_dir)
            for f in (skill_dir / subdir).rglob("*") if f.is_file() and not validate_within_dir(f, skill_dir)]
        return _err(f"File '{file_path}' not found in skill '{name}'.", available_files=available or None)
    if read_guard := _background_review_read_before_write_guard(name, target, "remove_file", file_path):
        return read_guard
    try:
        with skill_file_lock(provenance.lock_path()):
            provenance.refuse(skill_dir, target)
            target.unlink()
            _rmdir_if_empty(target.parent, skill_dir)
    except provenance.CatalogError as exc:
        return _err(str(exc))
    return {"success": True, "message": f"File '{file_path}' removed from skill '{name}'."}


# --- Main entry point ---------------------------------------------------------

# Set while replaying an approved staged skill write so skill_manage() does not re-gate it.
_skill_gate_bypass: _ctxvars.ContextVar[bool] = _ctxvars.ContextVar(
    "skill_gate_bypass", default=False)


def skill_digest(skill_dir: Path, *, reject_symlinks: bool = False) -> Optional[str]:
    """§5.2 content digest: sha256 over ``<relpath>\\0<sha256 hex>\\n`` entries sorted by POSIX
    relative path. Regular files only; symlinks ignored by default; ``__pycache__`` and ``.locks``
    skipped. With ``reject_symlinks=True`` any symlink (file or directory) in the tree returns
    None, so anchor capture can fail closed instead of hashing an empty tree."""
    skill_dir = Path(skill_dir)
    entries = []
    for dirpath, dirnames, filenames in os.walk(skill_dir, followlinks=False):
        for dirname in dirnames:
            if os.path.islink(os.path.join(dirpath, dirname)):
                if reject_symlinks:
                    return None
        dirnames[:] = [d for d in dirnames
                       if d not in ("__pycache__", ".locks")
                       and not os.path.islink(os.path.join(dirpath, d))]
        for filename in filenames:
            full = Path(dirpath) / filename
            if full.is_symlink():
                if reject_symlinks:
                    return None
                continue
            if not full.is_file():
                continue
            entries.append((full.relative_to(skill_dir).as_posix(),
                            hashlib.sha256(full.read_bytes()).hexdigest()))
    entries.sort(key=lambda e: e[0])
    body = "".join(f"{rel}\0{digest}\n" for rel, digest in entries)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


_GIT_ANCHOR_TIMEOUT = 5
# One staging anchor capture may run several git probes per target (up to 20 batch targets).
# A single global deadline keeps a slow or hostile repository from stretching one staged write
# into minutes; per-call timeouts are clamped to the remaining budget.
_ANCHOR_CAPTURE_TIMEOUT = 30.0
_ANCHOR_FAILURE_SCHEMA = 1


class _AnchorFailure(Exception):
    """Capture failed with a versioned reason; never escapes ``_skill_anchor_result``."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class _AnchorGit:
    """Hardened git runner for anchor capture, bounded by one global deadline.

    Every probe runs through ``workspace_git`` (``noninteractive_repo_git_env``): inherited
    ``GIT_DIR``/``GIT_WORK_TREE`` are dropped, repo-configured ``core.fsmonitor``/hooks/filters
    are neutralized, and ``GIT_OPTIONAL_LOCKS=0`` plus ``stdin=DEVNULL`` prevent prompting and
    index mutations (``status`` must not refresh the user's index or run its fsmonitor).
    """

    def __init__(self, deadline: float):
        self._deadline = deadline
        self._guarded: dict[str, Optional[tuple[str, dict[str, str]]]] = {}

    def check_deadline(self) -> None:
        if time.monotonic() >= self._deadline:
            raise _AnchorFailure("timeout")

    def _timeout(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise _AnchorFailure("timeout")
        return min(float(_GIT_ANCHOR_TIMEOUT), remaining)

    def _guard(self, directory: Path) -> tuple[str, dict[str, str]]:
        key = str(directory)
        if key not in self._guarded:
            try:
                guarded = workspace_git(directory)
            except Exception:
                logger.debug("skill anchor: workspace git unavailable for %s", directory, exc_info=True)
                guarded = None
            self._guarded[key] = (guarded.git, guarded.env) if guarded is not None else None
        guarded = self._guarded[key]
        if guarded is None:
            raise _AnchorFailure("capture_error")
        return guarded

    def run(self, directory: Path, *args: str, soft: bool = False) -> Optional[str]:
        """Hardened stdout of ``git -C directory <args>``, or None on non-zero exit.

        A per-call timeout or unavailable git returns None when ``soft`` is set (the caller
        falls back to sha256); otherwise it raises the matching reason. The global capture
        deadline always raises ``timeout``, even for soft probes.
        """
        timeout = self._timeout()
        try:
            git, env = self._guard(directory)
        except _AnchorFailure as exc:
            if soft and exc.reason == "capture_error":
                return None
            raise
        try:
            proc = subprocess.run(
                [git, "-C", str(directory), *harden_git_argv(args)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                stdin=subprocess.DEVNULL, check=False, timeout=timeout, env=env,
            )
        except subprocess.TimeoutExpired:
            if soft:
                return None
            raise _AnchorFailure("timeout") from None
        except OSError:
            if soft:
                return None
            raise _AnchorFailure("capture_error") from None
        return proc.stdout.strip() if proc.returncode == 0 else None


def _git_rev(directory: Path, *args: str, timeout: float = _GIT_ANCHOR_TIMEOUT) -> Optional[str]:
    """stdout of a hardened ``git -C directory <args>``, or None when git fails, times out, or cannot run."""
    try:
        return _AnchorGit(time.monotonic() + timeout).run(Path(directory), *args, soft=True)
    except _AnchorFailure:
        return None


def _git_status_entries(capture: _AnchorGit, repo: Path, rel: str) -> list[str]:
    """Porcelain status lines (including ignored entries) for *rel*, or unverifiable_tree."""
    out = capture.run(repo, "status", "--porcelain", "--untracked-files=all", "--ignored", "--", rel)
    if out is None:
        raise _AnchorFailure("unverifiable_tree")
    return out.splitlines() if out else []


def _git_tracks_symlink(capture: _AnchorGit, repo: Path, rel: str) -> bool:
    """True when any tracked index entry under *rel* is a symlink (mode ``120000``).

    Git stores a symlink itself, not its target, so a tree oid would stay unchanged when the
    link target changes outside the repository. Fail closed instead of anchoring that tree.
    """
    out = capture.run(repo, "ls-files", "-s", "--", rel)
    if out is None:
        raise _AnchorFailure("unverifiable_tree")
    return any(line.startswith("120000 ") for line in out.splitlines())


_DIGEST_EXCLUDED_DIRS = ("__pycache__", ".locks")


def _ignored_entry_is_digest_excluded(rel: str, line: str) -> bool:
    """True when an ignored status line lies under a directory ``skill_digest`` skips.

    ``skill_digest`` omits ``__pycache__`` and ``.locks`` directories by design, so their
    ignored contents must not turn a tracked skill into ``ignored_files``.
    """
    path = line[3:].strip()
    is_dir = path.endswith("/")
    parts = tuple(p for p in path.rstrip("/").split("/") if p)
    rel_parts = tuple(p for p in rel.split("/") if p and p != ".")
    if rel_parts:
        if parts[:len(rel_parts)] != rel_parts:
            return False
        parts = parts[len(rel_parts):]
    dir_parts = parts if is_dir else parts[:-1]
    return any(part in _DIGEST_EXCLUDED_DIRS for part in dir_parts)


def _git_target_dirty(repo: Path, rel: str, capture: Optional[_AnchorGit] = None) -> bool:
    """True when ``rel`` has tracked, staged or untracked changes in the git worktree."""
    capture = capture or _AnchorGit(time.monotonic() + _ANCHOR_CAPTURE_TIMEOUT)
    try:
        return any(not line.startswith("!! ") for line in _git_status_entries(capture, repo, rel))
    except _AnchorFailure:
        return True



def _skill_anchor_specs(payload: dict) -> dict[str, str | None]:
    """Map each skill target to its creation category (``None`` for non-create or absent category)."""
    ops = payload.get("operations")
    if isinstance(ops, list):
        default_name = payload.get("name")
        specs: dict[str, str | None] = {}
        for op in ops:
            if not isinstance(op, dict):
                continue
            name = op.get("name") or default_name
            if not isinstance(name, str) or not name:
                continue
            category = op.get("category") if op.get("action") == "create" else None
            if name not in specs or (specs[name] is None and category):
                specs[name] = category if isinstance(category, str) and category else None
        return specs
    name = payload.get("name")
    if not isinstance(name, str) or not name:
        return {}
    category = payload.get("category") if payload.get("action") == "create" else None
    return {name: category if isinstance(category, str) and category else None}


def _anchor_failure(reason: str) -> dict:
    """Schema 1 capture-failure marker stored next to (never instead of) the payload."""
    return {"schema": _ANCHOR_FAILURE_SCHEMA, "reason": reason}


def _skill_digest_target(capture: _AnchorGit, skill_dir: Path, skills_root: Path,
                         create_base: Path) -> dict:
    """Non-git ``sha256`` target relative to the skills root, or an explicit failure reason."""
    if skill_dir.is_relative_to(skills_root):
        rel, root_label = skill_dir.relative_to(skills_root).as_posix(), None
    elif create_base != skills_root and skill_dir.is_relative_to(create_base):
        rel, root_label = skill_dir.relative_to(create_base).as_posix(), "create_dir"
    else:
        raise _AnchorFailure("external_root")
    capture.check_deadline()
    value = skill_digest(skill_dir, reject_symlinks=True)
    if value is None:
        raise _AnchorFailure("symlink")
    target = {"kind": "sha256", "path": rel, "value": value}
    if root_label is not None:
        target["root"] = root_label
    return target


def _resolved_anchor_skill_dir(found: dict) -> Path:
    """Resolved skill directory, failing closed when the directory itself is a symlink."""
    skill_path = Path(found["path"])
    if skill_path.is_symlink():
        raise _AnchorFailure("symlink")
    return skill_path.resolve()


def _capture_git_target(capture: _AnchorGit, skill_dir: Path, skills_root: Path,
                        create_base: Path) -> tuple[dict, Optional[Path], Optional[str]]:
    """Anchor target for *skill_dir*, plus its repo/head when it is a ``git_tree`` target."""
    top = capture.run(skill_dir, "rev-parse", "--show-toplevel", soft=True)
    if not top:
        return _skill_digest_target(capture, skill_dir, skills_root, create_base), None, None
    repo = Path(top).resolve()
    try:
        rel = skill_dir.relative_to(repo).as_posix()
    except ValueError:
        raise _AnchorFailure("external_root") from None
    if _git_tracks_symlink(capture, repo, rel):
        raise _AnchorFailure("symlink")
    entries = _git_status_entries(capture, repo, rel)
    if any(not line.startswith("!! ") for line in entries):
        raise _AnchorFailure("dirty_worktree")
    ignored = any(line.startswith("!! ") and not _ignored_entry_is_digest_excluded(rel, line)
                  for line in entries)
    tree_ref = "HEAD^{tree}" if rel == "." else f"HEAD:{rel}"
    value = capture.run(repo, "rev-parse", tree_ref)
    if not value:
        if ignored:
            # Target directory is fully ignored (e.g. HERMES_HOME versioned with
            # /skills/ ignored): no tracked tree, so sha256 is exact and deterministic.
            return _skill_digest_target(capture, skill_dir, skills_root, create_base), None, None
        raise _AnchorFailure("unverifiable_tree")
    if ignored:
        raise _AnchorFailure("ignored_files")
    head = capture.run(repo, "rev-parse", "HEAD")
    if not head:
        raise _AnchorFailure("unverifiable_tree")
    return {"kind": "git_tree", "path": rel, "value": value}, repo, head


def _skill_anchor_result(payload: dict) -> tuple[Optional[dict], Optional[dict]]:
    """Capture the schema 1 staging anchor, plus a schema 1 failure marker on failure.

    Returns ``(anchor, None)`` on success, ``(None, None)`` when ``payload`` names no skill
    target, and ``(None, {"schema": 1, "reason": <code>})`` when capture fails. Failure reasons:
    ``dirty_worktree``, ``ignored_files`` (tracked skill plus ignored untracked files),
    ``multi_repo``, ``unverifiable_tree``, ``external_root``, ``invalid_target``,
    ``symlink``, ``timeout`` and ``capture_error``. Capture never raises and never blocks
    staging; the failure is logged at WARNING.

    §5.1 schema 1: ``{"schema": 1, "repo_head": <40-hex>|null, "targets": {<name>:
    {"kind": "git_tree"|"sha256"|"absent", "path": <posix>, "value"?: <hex>, "root"?: "create_dir"}}}``.
    ``git_tree`` paths are relative to the git worktree root and carry no ``root`` (a skill
    that is itself the worktree root uses ``HEAD^{tree}`` and path ``"."``). ``sha256`` targets
    are non-git skills under ``<home>/skills`` or a ``skills.create_dir`` root outside it; only
    the latter carries ``root="create_dir"``. A fully git-ignored local skill falls back to
    ``sha256``; a tracked skill with ignored files fails with ``ignored_files`` (ignored
    ``__pycache__``/``.locks`` directories are excluded, as in ``skill_digest``), and a tracked
    symlink or a symlinked skill directory fails with ``symlink``. The anchor
    describes the state at staging time, not necessarily what the agent read earlier (a
    foreground edit can land between read and staging), and capture runs after the pin outside
    the mutation lock, so pin and anchor can describe different states. Replay ignores the anchor.
    """
    try:
        specs = _skill_anchor_specs(payload)
        if not specs:
            return None, None
        skills_root = _skills_dir().resolve()
        create_base = _skill_create_base().resolve()
        capture = _AnchorGit(time.monotonic() + _ANCHOR_CAPTURE_TIMEOUT)
        targets: dict[str, dict] = {}
        repo_head: Optional[str] = None
        repo_root: Optional[Path] = None
        for name, category in sorted(specs.items()):
            capture.check_deadline()
            found = _find_skill(name)
            if not found:
                if _validate_name(name) is not None:
                    raise _AnchorFailure("invalid_target")
                if category is not None and _validate_category(category) is not None:
                    raise _AnchorFailure("invalid_target")
                rel = (category + "/" if category else "") + name
                target = {"kind": "absent", "path": rel}
                if create_base != skills_root:
                    target["root"] = "create_dir"
                targets[name] = target
                continue
            skill_dir = _resolved_anchor_skill_dir(found)
            target, repo, head = _capture_git_target(capture, skill_dir, skills_root, create_base)
            targets[name] = target
            if repo is not None:
                if repo_root is None:
                    repo_root = repo
                elif repo != repo_root:
                    raise _AnchorFailure("multi_repo")
                repo_head = repo_head or head
        if not targets:
            return None, None
        return {"schema": 1, "repo_head": repo_head, "targets": targets}, None
    except _AnchorFailure as exc:
        logger.warning("skill anchor capture failed (%s); staging without anchor", exc.reason)
        return None, _anchor_failure(exc.reason)
    except Exception:
        logger.warning("skill anchor capture failed (capture_error); staging without anchor", exc_info=True)
        return None, _anchor_failure("capture_error")


def _skill_anchor(payload: dict) -> Optional[dict]:
    """The schema 1 staging anchor for ``payload``, or None when capture fails or has no target.

    The failure reason is carried separately (see ``_skill_anchor_result``) and recorded as
    ``anchor_error`` on a staged pending record; a missing anchor is never "unchanged".
    """
    return _skill_anchor_result(payload)[0]


def _stage_write_with_anchor(wa, payload: dict, gist: str) -> dict:
    """``wa.stage_write`` the payload plus its captured anchor or failure marker; a substituted
    stub whose signature lacks those kwargs is called without them."""
    anchor, anchor_error = _skill_anchor_result(payload)
    extra = {}
    if anchor is not None or anchor_error is not None:
        params = inspect.signature(wa.stage_write).parameters
        if anchor is not None and "anchor" in params:
            extra["anchor"] = anchor
        if anchor_error is not None and "anchor_error" in params:
            extra["anchor_error"] = anchor_error
    return wa.stage_write(wa.SKILLS, payload, summary=gist, origin=wa.current_origin(), **extra)


def _run_write_gate(build_staging):
    """Shared write gate: None to proceed, else a JSON tool result (blocked/staged).
    ``build_staging(wa) -> (payload, gist)`` runs only when staging. Refuses the write if
    write_approval cannot be imported: whether the user asked to approve skill writes is
    unknown then."""
    try:
        from approval import write_approval as wa
    except Exception:
        logger.error("approval.write_approval could not be loaded; refusing the skill write", exc_info=True)
        return tool_error("Skill write refused: the write-approval module could not be loaded, so Hermes cannot tell "
                          "whether this write needs approval. Nothing was saved.", success=False)
    decision = wa.evaluate_gate(wa.SKILLS)
    if decision.allow:
        return None
    if decision.blocked:
        return tool_error(decision.message, success=False)
    payload, gist = build_staging(wa)
    if refusal := pin_staged_targets(payload):
        return json.dumps(refusal, ensure_ascii=False)
    record = _stage_write_with_anchor(wa, payload, gist)
    return json.dumps({"success": True, "staged": True, "pending_id": record["id"],
                       "gist": gist, "message": decision.message}, ensure_ascii=False)


def _apply_skill_write_gate(action, name, **payload_kwargs):
    """Flat-shape gate: stage the full kwargs so approval can replay them; bypassed during replay."""
    if action not in _ACTION_HANDLERS or _skill_gate_bypass.get():
        return None
    def _staging(wa):
        payload = {"action": action, "name": name,
                   **{k: v for k, v in payload_kwargs.items() if v is not None}}
        gist_kw = {k: payload[k] for k in ("content", "file_path", "old_string", "new_string") if k in payload}
        return payload, wa.skill_gist(action, name, **gist_kw)
    return _run_write_gate(_staging)


_FLAT_OP_KEYS = ("content", "category", "file_path", "file_content", "old_string", "new_string",
                 "absorbed_into", "operations")


def _skill_manage_from(payload: dict[str, Any], **extra) -> str:
    """Call ``skill_manage`` with the flat-shape fields (and absorbed_into/operations) of ``payload``."""
    return skill_manage(
        action=payload.get("action", ""), name=payload.get("name", ""),
        replace_all=payload.get("replace_all", False),
        **{k: payload.get(k) for k in _FLAT_OP_KEYS}, **extra)


def apply_skill_pending(payload: dict[str, Any], origin: str = "foreground") -> str:
    """Replay a staged skill write, bypassing the gate (the /skills approve handler). A write the
    background-review fork staged keeps its mandatory scan; only the scan, not the fork's other
    guards, follows it, since the approving user has not skill_view'd the target. Refused when a file
    it would replace was edited after it was staged: approving would discard that newer edit."""
    from tools.skill_provenance import BACKGROUND_REVIEW
    token = _skill_gate_bypass.set(True)
    bg_token = _replaying_background_write.set(origin == BACKGROUND_REVIEW)
    try:
        with _skill_mutation_locks(sorted({pin["name"] for pin in payload.get("replaces") or ()})):
            if changed := changed_since_staged(payload):
                return tool_error(
                    f"Not applied: {', '.join(changed)} changed after this write was proposed, and approving it "
                    "would discard the newer edit. It stays pending: reject it, or ask for the change again.",
                    success=False)
            follow = later_writes_follow(payload)
            result = _skill_manage_from(payload)
            if json.loads(result).get("success"):
                follow()
            return result
    finally:
        _replaying_background_write.reset(bg_token)
        _skill_gate_bypass.reset(token)


def _act_patch(a):
    """Two shapes: old_string/new_string = targeted replacement (validated in _patch_skill so the
    tool and the helper give the same guidance); content alone = full rewrite (the old 'edit')."""
    if a["content"] and (a["old_string"] or a["new_string"] is not None):
        return tool_error(_PATCH_EITHER_OR, success=False)
    if a["content"]:
        return _edit_skill(a["name"], a["content"])
    return _patch_skill(a["name"], a["old_string"], a["new_string"], a["file_path"], a["replace_all"])


# action -> handler(args dict) returning a result dict, or a tool_error JSON string for
# argument-shape errors. "edit" is a legacy alias for a full rewrite (not in the schema).
_ACTION_HANDLERS = {
    "create": lambda a: _create_skill(a["name"], a["content"], a["category"]),
    "edit": lambda a: _edit_skill(a["name"], a["content"]),
    "patch": _act_patch,
    "delete": lambda a: _delete_skill(a["name"], absorbed_into=a["absorbed_into"]),
    "write_file": lambda a: _write_file(a["name"], a["file_path"], a["file_content"]),
    "remove_file": lambda a: _remove_file(a["name"], a["file_path"])}


def _record_success(action, name, result, *, file_path, absorbed_into, task_id,
                    session_id, ledger_before, folder):
    """Best-effort post-mutation side effects (never break the tool). Clears the prompt cache and
    captures the after-state of ``folder`` now (a later batch op changes it), then returns the step
    that publishes the edit: ledger row and curator telemetry (``on_skill_lifecycle`` for plugins).
    ``folder`` is where the write landed: the edit may have changed what ``name`` resolves to."""
    after = None
    edited = name
    if len(Path(name).parts) > 1 and folder:
        # Views and the curator know the skill by its display name. Credited to ``category/name``, an edit
        # never reached that record, and a skill reviews keep improving aged out as unused.
        edited = skill_usage.read_skill_name(Path(folder) / "SKILL.md", fallback=Path(name).name)
    with suppress(Exception):
        after = skill_ledger.capture_before(None if action == "delete" else folder)
    with suppress(Exception):
        # health: allow PLC0415 -- loads the prompt stack, needed only after a write
        from agent.prompt_builder import clear_skills_system_prompt_cache
        clear_skills_system_prompt_cache(clear_snapshot=True)
    return lambda: _publish_success(
        action, name, result, file_path=file_path, absorbed_into=absorbed_into, task_id=task_id,
        session_id=session_id, before=ledger_before, after=after, edited=edited)


def _publish_success(action, name, result, *, file_path, absorbed_into, task_id, session_id,
                     before, after, edited) -> None:
    with suppress(Exception):
        # delete: consolidation vs prune, and whether the recoverable archive handled it
        _evidence = ({"absorbed_into": absorbed_into, "archived": bool(result.get("_archived"))}
                     if action == "delete" else {})
        _evidence.update({k: v for k, v in (("session_id", session_id), ("file_path", file_path)) if v})
        # A failed capture is not an empty folder: undoing such a row would delete untouched files.
        if action == "delete" or (before is not None and after is not None):
            skill_ledger.record_mutation(action, name, before=before or [], after=after, evidence=_evidence)
    # The curator's report ran before approval. A cron failure must not replay the committed delete.
    destination = absorbed_into.strip() if isinstance(absorbed_into, str) else ""
    if action == "delete" and destination and _replaying_background_write.get():
        try:
            cron_jobs.rewrite_skill_refs(consolidated={name: destination})
        except Exception:
            logger.warning("Could not forward cron references for approved skill %s", name, exc_info=True)
            result["cron_warning"] = f"Check scheduled jobs: could not update skill references from '{name}' to '{destination}'."
    # Curator telemetry: only the background review fork marks a skill agent-created
    # (foreground creates belong to the user). A recoverable curator archive keeps its
    # record as STATE_ARCHIVED (`hermes curator status`/`restore`); only a hard delete forgets.
    with suppress(Exception):
        # During the curator consolidation pass, a verified consolidation must be RECOVERABLE: archival into
        # ~/.hermes/skills/.archive/ is documented as the maximum destructive action the curator may take,
        # and `hermes curator restore` promises the skill can be brought back. Route through the recoverable
        # archive primitive instead of permanent rmtree so a misjudged consolidation can be undone (#29912).
        # Foreground, user-directed deletes keep their existing hard-delete semantics.
        if action == "create":
            skill_usage.record_created(name, agent_created=skill_provenance.is_background_review(),
                                       task_id=task_id, session_id=session_id)
        elif action in {"patch", "edit", "write_file", "remove_file"}:
            skill_usage.bump_patch(edited, action=action, task_id=task_id, session_id=session_id)
        elif action == "delete" and not result.get("_archived"):
            skill_usage.forget(name)


def skill_manage(
    action: str, name: str, content: str | None = None, category: str | None = None, file_path: str | None = None,
    file_content: str | None = None, old_string: str | None = None, new_string: str | None = None,
    replace_all: bool = False, absorbed_into: str | None = None, task_id: str | None = None,
    session_id: str | None = None, operations=None, _pending: list | None = None,
    _folders: set | None = None) -> str:
    """Dispatch to the action handler -> JSON string. ``operations`` (atomic batch shape,
    see _skill_manage_batch) overrides the flat fields. A batch passes ``_pending`` to collect each
    op's ``(folder written, publish step)`` instead of publishing an edit it may still undo, and
    ``_folders``, the only folders it can undo."""
    if operations is not None:
        return _skill_manage_batch(
            operations, default_name=name or None, task_id=task_id, session_id=session_id)
    if (preflight := _background_review_preflight(action, name)) is not None:
        return json.dumps(preflight, ensure_ascii=False)
    # Approval gate: skills are too large to review inline, so they always stage regardless
    # of origin; bypassed when replaying an approved staged write.
    args = dict(content=content, category=category, file_path=file_path, file_content=file_content,
                old_string=old_string, new_string=new_string, replace_all=replace_all,
                absorbed_into=absorbed_into)
    if (gate_result := _apply_skill_write_gate(action, name, **args)) is not None:
        return gate_result
    if (shape_err := _op_shape_error(action, args)) is not None:
        return tool_error(shape_err, success=False)
    # Validate before the lock is keyed on the name, so a rejected name never touches .locks/
    # (create takes a bare name; the other actions also accept ``category/name``).
    if (name_err := _validate_name(name if action == "create" or not name else Path(name).name)) is not None:
        return json.dumps(_err(name_err), ensure_ascii=False)
    # A mutation is read-modify-write even when its action eventually delegates
    # to a helper: guards, ledger capture, patch matching, validation, rollback,
    # and the atomic replacement all belong to the same ownership window.
    with _skill_mutation_lock(name):
        # Ledger pre-capture: telemetry, not a gate — failures must NEVER block the mutation. delete
        # destroys the whole package (consolidation may have re-homed support files first), so
        # complete it from the newest curator backup or a restore is hollow.
        # Audit ledger (tracker #79686 P3): capture the pre-mutation state of the skill directory so every
        # mutation — any actor — lands in the append-only JSONL ledger with before/after blobs.
        _pre = _ledger_before = None
        with suppress(Exception):
            _pre = _find_skill(name) or _orphan_to_restore(name, action, file_path)
            _ledger_before = skill_ledger.capture_before(
                _pre["path"] if _pre else None, complete_package=(action == "delete"), skill=name)
        if _folders is not None and _pre and Path(_pre["path"]).resolve() not in _folders:
            return json.dumps(_err(
                f"'{name}' now means the skill in {_pre['path']}, because an earlier operation changed a display "
                "name. This batch has no copy of that skill to undo to. Name it by its folder and retry."))
        handler = _ACTION_HANDLERS.get(action, lambda a: _err(
            f"Unknown action '{action}'. Use: create, edit, patch, delete, write_file, remove_file"))
        result = handler({"name": name, **args})
        if isinstance(result, str):
            return result  # tool_error JSON for argument-shape problems (patch)
        if result.get("success"):
            folder = Path(result["skill_md"]).parent if action == "create" else _pre and _pre["path"]
            publish = _record_success(
                action, name, result, file_path=file_path, absorbed_into=absorbed_into,
                task_id=task_id, session_id=session_id, ledger_before=_ledger_before, folder=folder)
            if _pending is None:
                publish()
            else:
                _pending.append((folder, publish))
    return json.dumps(result, ensure_ascii=False)


# --- OpenAI Function-Calling Schema -------------------------------------------

def _skill_manage_description(desc_limit: int = SKILL_PROMPT_DESC_LIMIT) -> str:
    return (
        "Create, update or delete skills: your procedural memory for recurring "
        "tasks. The operations apply atomically — any failure rolls "
        "every touched skill back. Ops: create (lands in "
        "the profile's skills directory or configured skills.create_dir; must precede that skill's other "
        "ops), patch (targeted old_string/new_string fix — preferred), "
        "write_file/remove_file (supporting files), delete (sole "
        "op only). Existing skills are modified wherever they live. "
        f"Description: max {desc_limit} chars, 'Use when <trigger>. <behavior>.', never "
        "the category name (the index shows it). Write lessons, not logs: "
        "imperative rule + why, no PR numbers/dates/incident narration, one "
        "rule per lesson, references/ named by topic (extend before adding). "
        "skill_view() shows format conventions."
    )


def _skill_manage_schema_overrides() -> dict | None:
    """The description's char budget follows the active profile's skills.index_desc_limit. The default
    width keeps the static schema bytes, so an unconfigured install's tools[] never changes."""
    limit = get_skill_desc_limit()
    return None if limit == SKILL_PROMPT_DESC_LIMIT else {"description": _skill_manage_description(limit)}


_NAME = {"type": "string"}
_OLD_STRING = {"type": "string",
               "description": "Text to find (same matching semantics as the patch tool)."}
_NEW_STRING = {"type": "string", "description": "Replacement; empty string deletes the match."}
_FILE_PATH = {
    "type": "string",
    "description": (
        "Path RELATIVE to the skill's own directory, e.g. 'references/api.md' — no leading "
        "slash, never absolute; first segment references/, templates/, scripts/, or assets/."
    ),
}  # stated once (write_file); patch/remove_file point at it


def _op_schema(action: str, props: dict, required: tuple) -> dict:
    """One self-contained per-action op shape. ``additionalProperties: false`` is what lets a
    grammar-constrained backend refuse another action's text slot outright."""
    return {"type": "object", "additionalProperties": False,
            "properties": {"name": _NAME, "action": {"type": "string", "enum": [action]}, **props},
            "required": ["name", "action", *required]}


SKILL_MANAGE_SCHEMA = {
    "name": "skill_manage",
    # ONE advertised call shape (memory-tool pattern): the call IS an operations
    # array. The legacy flat shape (top-level action/name/content/...) is still
    # ACCEPTED for old transcripts and staged-write replay, but not advertised.
    "description": _skill_manage_description(),
    "parameters": {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "description": (
                    "Ordered ops (a single edit is a list of one); each names its target skill (lowercase, hyphens/underscores, "
                    "max 64 chars). Each action is its own shape; another action's text slot is invalid."
                ),
                # Per-action branches, not one flat union: with one object holding content /
                # new_string / file_content side by side, a 27B model that just used write_file
                # kept emitting file_content on create and the whole batch rolled back (#112677).
                "items": {"anyOf": [
                    _op_schema("create", {
                        "content": {"type": "string",
                                    "description": "Full SKILL.md text (YAML frontmatter + markdown body)."},
                        "category": {"type": "string",
                                     "description": "Optional category subdir (e.g. 'devops')."},
                    }, ("content",)),
                    _op_schema("patch", {
                        "old_string": _OLD_STRING, "new_string": _NEW_STRING,
                        "replace_all": {"type": "boolean",
                                        "description": "Replace all occurrences.", "default": False},
                        "file_path": {"type": "string",
                                      "description": "Optional supporting file (write_file's shape); default SKILL.md."},
                    }, ("old_string", "new_string")),
                    _op_schema("patch", {
                        "content": {"type": "string",
                                    "description": "Full SKILL.md rewrite (REPLACES the whole file; last resort — read it via skill_view() first)."},
                    }, ("content",)),
                    _op_schema("write_file", {
                        "file_path": _FILE_PATH,
                        "file_content": {"type": "string", "description": "Full text of the supporting file."},
                    }, ("file_path", "file_content")),
                    _op_schema("remove_file", {
                        "file_path": {"type": "string", "description": "Supporting file (write_file's shape)."},
                    }, ("file_path",)),
                    # `absorbed_into` stays in the delete shape: with additionalProperties:false a
                    # grammar-constrained backend would otherwise strip it and the curator's
                    # consolidation delete guard would fail-close every consolidation.
                    _op_schema("delete", {
                        "absorbed_into": {"type": "string",
                                          "description": "Curator consolidation only: umbrella skill "
                                                         "that absorbed this one (must exist)."},
                    }, ()),
                ]},
            },
            # Also accepted, never advertised: the legacy flat single-op fields.
        },
        "required": ["operations"],
    },
}


# --- Registry ---
from tools.registry import registry, tool_error

registry.register(
    name="skill_manage", toolset="skills", schema=SKILL_MANAGE_SCHEMA, emoji="📝",
    dynamic_schema_overrides=_skill_manage_schema_overrides,
    handler=lambda args, **kw: _skill_manage_from(
        args, task_id=kw.get("task_id"), session_id=kw.get("session_id")),
    # The flat single-op shape old transcripts replay, and the batch's top-level default name.
    compat_args=("action", "name", "content", "category", "file_path", "file_content", "old_string",
                 "new_string", "replace_all", "absorbed_into"))
