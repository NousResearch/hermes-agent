#!/usr/bin/env python3
"""Skill Manager Tool — agent-managed skill creation & editing.

Skills are the agent's procedural memory (narrow "how to do X"; MEMORY.md/USER.md are
broad, declarative). New skills land in ~/.hermes/skills/ (or ``skills.create_dir``);
existing skills (bundled, hub, user) are modified in place. Layout:
``<skills>/[category/]<skill>/SKILL.md`` + optional ``references/ templates/ scripts/ assets/``.
"""

import contextvars as _ctxvars
import hashlib
import json
from contextlib import ExitStack, suppress
import logging
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hermes_yaml as yaml

from utils import atomic_write_text, is_truthy_value
from hermes_cli.config import cfg_get
from agent.skill_utils import (
    extract_skill_description,
    get_skill_desc_limit,
    is_skill_description_truncated_for_prompt,
    parse_frontmatter as _parse_frontmatter,
    SKILL_PROMPT_DESC_LIMIT)
from tools.skill_manager_guards import (
    _background_review_delete_guard, _background_review_preflight, _background_review_read_before_write_guard,
    _containing_skills_root, _curator_consolidation_delete_guard, _is_path_redirect, _pinned_guard,
    _validate_delete_target, _is_background_review, _refusal as _err)
from tools.skill_manager_batch import (
    _PATCH_EITHER_OR, _PATCH_NEEDS_NEW_STRING, _PATCH_NEEDS_OLD_STRING, _op_shape_error, _skill_manage_batch)
from tools.skill_manager_scan import (
    _background_origin, _introduced_findings, _replaying_background_write, _scan_baseline)
from tools.skills_guard import scan_skill, should_allow_install, format_scan_report
from tools.skills_tool import _skills_dir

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
        if baseline is not None:
            result = _introduced_findings(skill_dir, result, baseline)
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


def _skill_mutation_lock(name: str):
    """Exclusive lock held across one skill's whole read-modify-write; thread-re-entrant."""
    from tools.skill_usage import skill_file_lock
    return skill_file_lock(_skill_lock_path(name))


def _skill_mutation_locks(names):
    """Every lock of an atomic batch, acquired in one stable path order (deadlock-free across batches)."""
    from tools.skill_usage import skill_file_lock
    stack = ExitStack()
    for lock_path in sorted({_skill_lock_path(n) for n in names}):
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
    if not isinstance(name, str) or not name:
        return "Skill name is required."
    return _check_identifier(
        name, "Skill name", f"Invalid skill name '{name}'. {_NAME_RULE} Must start with a letter or digit.")


def _validate_skill_reference(name: str) -> Optional[str]:
    """Validate a bare name or the safe ``category/name`` lookup form.

    Mutation hooks may hand ``name`` to another filesystem.  Validate every
    path component before a callback sees it so a categorized lookup cannot
    smuggle an absolute path or ``..`` through an otherwise-valid basename.
    """
    if not isinstance(name, str) or not name:
        return "Skill name is required."
    normalized = name.replace("\\", "/")
    parts = normalized.split("/")
    if normalized.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        return f"Invalid skill name '{name}'. Path traversal and absolute paths are not allowed."
    for part in parts:
        if err := _validate_name(part):
            return err
    return None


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


def _resolve_skill_dir(name: str, category: str | None = None) -> Path:
    """New-skill dir; honors ``skills.create_dir`` (e.g. a shared fleet dir)."""
    base = _skills_dir()
    try:
        from agent.skill_utils import get_skill_create_dir
        base = get_skill_create_dir() or base
    except Exception:
        logger.debug("skills.create_dir lookup failed", exc_info=True)
    return base / (category or "") / name


def _iter_skill_dirs(root: Path):
    from agent.skill_utils import is_excluded_skill_path
    for skill_md in root.rglob("SKILL.md"):
        if not is_excluded_skill_path(skill_md):
            yield skill_md.parent


def _read_frontmatter_name(skill_md: Path) -> Optional[str]:
    """Read a SKILL.md's frontmatter ``name:`` — the name skills_list displays.

    Fail-quiet on unreadable files: the fallback lookup in ``_find_skill``
    must never break the directory-name match, and an unreadable SKILL.md
    simply has no second name to offer. The value is truncated with the
    same ``MAX_NAME_LENGTH`` budget skills_list applies when displaying it.
    """
    try:
        from agent.skill_utils import parse_frontmatter

        content = skill_md.read_text(encoding="utf-8-sig", errors="replace")[:4000]
        frontmatter, _ = parse_frontmatter(content)
    except OSError:
        logger.debug("frontmatter read failed for %s", skill_md, exc_info=True)
        return None
    name = frontmatter.get("name")
    if isinstance(name, str):
        return name[:MAX_NAME_LENGTH]
    return None


def _find_skill(name: str) -> Optional[dict[str, Any]]:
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
    silently mutating the wrong skill; the directory name still resolves."""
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
    display_matches: list[Path] = []
    seen_display: set = set()
    for skills_dir in get_all_skills_dirs():
        if not skills_dir.exists():
            continue
        for skill_dir in _iter_skill_dirs(skills_dir):
            if skill_dir.name == name:
                return {"path": skill_dir}
            if local_root is not None:
                resolved = skill_dir.resolve()
                if (resolved.is_relative_to(local_root)
                        and resolved.relative_to(local_root).as_posix() == name):  # POSIX form
                    return {"path": skill_dir}
            if _read_frontmatter_name(skill_dir / "SKILL.md") == name:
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


def _validate_file_path(file_path: str) -> Optional[str]:
    """Validate a write_file/remove_file path: under an allowed subdir, no escape."""
    from utils.path_safety import has_traversal_component
    if not file_path:
        return "file_path is required."
    parts = Path(file_path).parts
    # Traversal first, so the SKILL.md exception is unreachable by a traversal-laden path.
    if has_traversal_component(file_path):
        return "Path traversal ('..') is not allowed."
    # SKILL.md lives at the skill root; accept 'SKILL.md' and '<skill>/SKILL.md'.
    if parts and parts[-1] == "SKILL.md" and len(parts) in (1, 2):
        return None
    if not parts or parts[0] not in ALLOWED_SUBDIRS:
        allowed = ", ".join(sorted(ALLOWED_SUBDIRS))
        return f"File must be under one of: {allowed}. Got: '{file_path}'"
    if len(parts) < 2:
        return f"Provide a file path, not just a directory. Example: '{parts[0]}/myfile.md'"
    return None


def _resolve_supporting_file(skill_dir: Path, file_path: str):
    """Validate ``file_path`` and resolve it inside ``skill_dir``
    -> ``(target, None)`` | ``(None, error_dict)``."""
    from utils.path_safety import validate_within_dir
    target = skill_dir / (file_path or "")
    err = _validate_file_path(file_path) or validate_within_dir(target, skill_dir)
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
                   content: str, *, read_guard_checked: bool = False) -> Optional[dict[str, Any]]:
    """Read-before-write guard (existing targets only), the description budget for the root SKILL.md
    (whichever action and file_path reach it), atomic write, then the security scan; a blocked scan
    restores the original (or unlinks a new file). Error dict or None."""
    original = None
    if target.exists():
        if (not read_guard_checked
                and (read_guard := _background_review_read_before_write_guard(
                    name, target, action, label))):
            return read_guard
        original = target.read_text(encoding="utf-8-sig")
    if target == skill_dir / "SKILL.md" and (err := _description_budget_error(content, before=original)):
        return _err(err)
    scope, baseline, scan_error = _scan_baseline(skill_dir, target)
    if scan_error:
        return _err(scan_error)
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(target.parent)
    atomic_write_text(target, content, preserve_mode=True, create_mode=0o644)
    scan_error = _security_scan_skill(skill_dir, baseline, scope)
    if not scan_error:
        return None
    if original is not None:
        atomic_write_text(target, original, preserve_mode=True)
    else:  # a dangling symlink's write created its destination: remove that, keep the link
        target.resolve().unlink(missing_ok=True)
    return _err(scan_error)


def _run_pre_skill_hook(hook_name: str, *, allow_redirect: bool = False,
                        require_handled_path: bool = False,
                        **kwargs) -> Optional[Dict[str, Any]]:
    """Resolve the first valid skill-hook directive; dispatch failures fail open.

    Callback exceptions are already isolated by the plugin manager.  The outer
    guard protects the discovery/dispatch layer itself so a broken plugin
    runtime cannot turn a skill mutation into an unhandled tool exception.
    """
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if not has_hook(hook_name):
            return None
        hook_results = invoke_hook(hook_name, **kwargs)
    except Exception:
        logger.warning("Skill hook dispatch failed for %s; continuing", hook_name, exc_info=True)
        return None
    for hook_result in hook_results:
        if not isinstance(hook_result, dict):
            continue
        action = str(hook_result.get("action") or "").strip().lower()
        if action == "block":
            reason = hook_result.get("reason") or hook_result.get("message")
            return {"action": "block", "reason": (
                reason if isinstance(reason, str) and reason.strip()
                else "Skill mutation blocked by plugin")}
        if action == "handled":
            if _skill_hook_batch_size.get() > 1:
                return {"action": "block", "reason": (
                    f"{hook_name} returned action='handled' inside a multi-operation atomic batch; "
                    "plugin-owned effects cannot be rolled back")}
            path = hook_result.get("path")
            if require_handled_path:
                if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
                    return {"action": "block", "reason": (
                        f"{hook_name} returned action='handled' without a non-empty path")}
                expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
                if not expanded.is_absolute():
                    return {"action": "block", "reason": (
                        f"{hook_name} returned action='handled' with a non-absolute path")}
                path = str(expanded.resolve(strict=False))
            return {"action": "handled", **(
                {"path": str(path)} if isinstance(path, (str, os.PathLike)) and str(path) else {})}
        if action == "redirect" and allow_redirect:
            path = hook_result.get("path")
            if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
                return {"action": "block", "reason": (
                    f"{hook_name} returned action='redirect' without a non-empty path")}
            return {"action": "redirect", "path": str(path)}
    return None


def _skill_hook_short_circuit(directive: Optional[Dict[str, Any]], message: str):
    """Normalize block/handled directives to a tool result; redirect continues."""
    if not directive:
        return None
    if directive["action"] == "block":
        return _err(directive["reason"])
    if directive["action"] == "handled":
        return {
            "success": True,
            "message": message,
            "hook_handled": True,
            **({"path": directive["path"]} if directive.get("path") else {}),
        }
    return None


def _resolve_skill_redirect(name: str, category: Optional[str], raw_path: str):
    """Return a safe, discoverable create target or ``(None, error)``.

    Redirects remain useful for configured shared/external skill roots, but
    never write to an arbitrary plugin-selected directory.  The target must be
    absolute, end in the requested skill name, and stay under a root already
    visible to skill discovery (or the configured create root).
    """
    expanded = Path(os.path.expandvars(os.path.expanduser(raw_path)))
    if not expanded.is_absolute():
        return None, "Skill create redirect path must be absolute."
    try:
        target = expanded.resolve(strict=False)
    except OSError as exc:
        return None, f"Could not resolve skill create redirect path: {exc}"
    if target.name != name:
        return None, f"Skill create redirect path must end with '/{name}'."
    from agent.skill_utils import get_all_skills_dirs
    roots = list(get_all_skills_dirs()) + [_resolve_skill_dir(name, category).parent]
    allowed = False
    for root in roots:
        try:
            resolved_root = Path(root).resolve(strict=False)
            if target != resolved_root and target.is_relative_to(resolved_root):
                allowed = True
                break
        except (OSError, RuntimeError, ValueError):
            continue
    if not allowed:
        return None, (
            "Skill create redirect must stay under a configured skills root "
            "(skills.create_dir or skills.external_dirs).")
    return target, None


_skill_post_hook_buffer: "_ctxvars.ContextVar[Optional[List[Tuple[str, Dict[str, Any]]]]]" = (
    _ctxvars.ContextVar("skill_post_hook_buffer", default=None))


def _run_post_skill_hook(hook_name: str, **kwargs) -> None:
    """Emit one post hook, or buffer it until an atomic batch commits/rolls back."""
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if not has_hook(hook_name):
            return
        buffered = _skill_post_hook_buffer.get()
        if buffered is not None:
            buffered.append((hook_name, dict(kwargs)))
            return
        invoke_hook(hook_name, **kwargs)
    except Exception:
        logger.warning("Skill post hook dispatch failed for %s", hook_name, exc_info=True)


def _flush_skill_post_hooks(events, *, batch_error: Optional[str] = None) -> None:
    """Flush deferred batch observers once; rolled-back attempts report failure."""
    for hook_name, payload in events:
        if batch_error is not None:
            payload = {**payload, "success": False, "error": batch_error}
        _run_post_skill_hook(hook_name, **payload)


def _skill_post_hook_payload(action: str, name: str, args: Dict[str, Any],
                             result: Dict[str, Any]) -> Dict[str, Any]:
    """Build the documented exact payload for one completion observer."""
    payload: Dict[str, Any] = {
        "name": name,
        "success": bool(result.get("success")),
        "error": None if result.get("success") else str(result.get("error") or "unknown error"),
    }
    builder = _SKILL_POST_PAYLOAD_BUILDERS.get(action)
    if builder is not None:
        payload.update(builder(args, result))
    return payload


def _create_post_payload(args: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    path = result.get("path", "") if result.get("hook_handled") else ""
    if result.get("success") and not result.get("hook_handled") and result.get("skill_md"):
        path = str(Path(result["skill_md"]).parent.resolve(strict=False))
    return {"category": args.get("category"), "path": str(path or "")}


def _edit_post_payload(_args: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    return {"path": str(result.get("path") or "")}


def _patch_post_payload(args: Dict[str, Any], _result: Dict[str, Any]) -> Dict[str, Any]:
    return {"file_path": args.get("file_path"), "replace_all": bool(args.get("replace_all"))}


def _supporting_file_post_payload(args: Dict[str, Any], _result: Dict[str, Any]) -> Dict[str, Any]:
    return {"file_path": args.get("file_path")}


def _delete_post_payload(args: Dict[str, Any], _result: Dict[str, Any]) -> Dict[str, Any]:
    return {"absorbed_into": args.get("absorbed_into")}


_SKILL_POST_PAYLOAD_BUILDERS = {
    "create": _create_post_payload,
    "edit": _edit_post_payload,
    "patch": _patch_post_payload,
    "write_file": _supporting_file_post_payload,
    "remove_file": _supporting_file_post_payload,
    "delete": _delete_post_payload,
}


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


def _clip(text: str, n: int, ellipsis: str) -> str:
    return text[:n] + (ellipsis if len(text) > n else "")


# --- Core actions -------------------------------------------------------------

def _create_skill(name: str, content: str, category: str | None = None) -> dict[str, Any]:
    if err := (_validate_name(name) or _validate_category(category)
               or _validate_frontmatter(content) or _validate_content_size(content)):
        return _err(err)
    directive = _run_pre_skill_hook(
        "pre_skill_create:guard", allow_redirect=True, require_handled_path=True,
        name=name, content=content, category=category)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' created by plugin."):
        return result
    redirect_path = directive.get("path") if directive and directive["action"] == "redirect" else None
    if existing := _find_skill(name):
        return _err(f"A skill named '{name}' already exists at {existing['path']}.")

    directive = _run_pre_skill_hook(
        "pre_skill_create", allow_redirect=True, require_handled_path=True,
        name=name, content=content, category=category)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' created by plugin."):
        return result
    if directive and directive["action"] == "redirect":
        redirect_path = directive["path"]

    redirected = redirect_path is not None
    if redirected:
        skill_dir, redirect_error = _resolve_skill_redirect(name, category, redirect_path)
        if redirect_error:
            return _err(redirect_error)
        assert skill_dir is not None
    else:
        skill_dir = _resolve_skill_dir(name, category)
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(skill_dir.parent)
    if redirected and (skill_dir.exists() or skill_dir.is_symlink() or _is_path_redirect(skill_dir)):
        return _err(
            f"Cannot redirect skill '{name}' to {skill_dir}: the target already exists. "
            "Redirect targets must be new so create and atomic rollback never remove pre-existing content.")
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
                        "directory, or unreadable). Choose another name, or move/remove that path and retry.")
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


def _edit_skill(name: str, content: str) -> dict[str, Any]:
    """Replace the SKILL.md of any existing skill (full rewrite)."""
    if err := (_validate_skill_reference(name) or _validate_frontmatter(content)
               or _validate_content_size(content)):
        return _err(err)
    directive = _run_pre_skill_hook(
        "pre_skill_edit:guard", name=name, content=content)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' edited by plugin."):
        return result
    skill_dir, guard = _locate_for_write(name, "edit")
    if guard:
        return guard
    assert skill_dir is not None
    skill_md = skill_dir / "SKILL.md"
    if read_guard := _background_review_read_before_write_guard(
            name, skill_md, "edit", "SKILL.md"):
        return read_guard
    old_content = skill_md.read_text(encoding="utf-8-sig")
    directive = _run_pre_skill_hook(
        "pre_skill_edit", name=name, content=content, old_content=old_content)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' edited by plugin."):
        return result

    # SKILL.md always exists here (_find_skill requires it), so a blocked scan restores it.
    if guard := _guarded_write(
            name, skill_dir, skill_md, "edit", "SKILL.md", content,
            read_guard_checked=True):
        return guard
    result = {
        "success": True, "message": f"Skill '{name}' updated (full rewrite).",
        "path": str(skill_dir), "_change": {"description": _description_preview(content)}}
    return _add_description_prompt_preview(result, content)


def _patch_skill(name: str, old_string: str, new_string: str, file_path: str | None = None,
                 replace_all: bool = False) -> dict[str, Any]:
    """Targeted find-and-replace in SKILL.md (default) or a supporting file; unique match unless replace_all."""
    if err := _validate_skill_reference(name):
        return _err(err)
    if not old_string:
        return _err(_PATCH_NEEDS_OLD_STRING)
    if new_string is None:
        return _err(_PATCH_NEEDS_NEW_STRING)
    # No old_string == new_string guard here: fuzzy_find_and_replace rejects that with a
    # richer error (file_preview) this layer cannot produce.
    directive = _run_pre_skill_hook(
        "pre_skill_patch:guard", name=name, old_string=old_string, new_string=new_string,
        file_path=file_path, replace_all=replace_all)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' patched by plugin."):
        return result
    skill_dir, guard = _locate_for_write(name, "patch")
    if guard:
        return guard
    assert skill_dir is not None
    target_label = file_path or "SKILL.md"
    if file_path:
        target, err = _resolve_supporting_file(skill_dir, file_path)
        if err:
            return err
    else:
        target = skill_dir / "SKILL.md"
    assert target is not None
    if not target.exists():
        return _err(f"File not found: {target.relative_to(skill_dir)}")
    if read_guard := _background_review_read_before_write_guard(name, target, "patch", target_label):
        return read_guard
    content = target.read_text(encoding="utf-8-sig")

    # Use the same fuzzy matching engine as the file patch tool.
    from tools.fuzzy_match import fuzzy_find_and_replace
    correction_notes = []
    new_content, match_count, _strategy, match_error = fuzzy_find_and_replace(
        content, old_string, new_string, replace_all, correction_notes=correction_notes)
    if match_error:
        with suppress(Exception):
            from tools.fuzzy_match import format_no_match_hint
            match_error += format_no_match_hint(match_error, match_count, old_string, content)
        return _err(match_error) | {"file_preview": _clip(content, 500, "...")}
    if err := _validate_content_size(new_content, label=target_label):
        return _err(err)
    if not file_path and (err := _validate_frontmatter(new_content)):
        return _err(f"Patch would break SKILL.md structure: {err}")
    directive = _run_pre_skill_hook(
        "pre_skill_patch", name=name, old_string=old_string, new_string=new_string,
        file_path=file_path, replace_all=replace_all)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' patched by plugin."):
        return result
    if guard := _guarded_write(
            name, skill_dir, target, "patch", target_label, new_content,
            read_guard_checked=True):
        return guard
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
    return result


def _delete_skill(name: str, absorbed_into: Optional[str] = None) -> dict[str, Any]:
    """Delete a skill. ``absorbed_into``: None = undeclared (legacy, accepted); "" = explicit prune;
    "<skill>" = absorbed into that umbrella, which must exist (so the model can't claim one)."""
    if err := _validate_skill_reference(name):
        return _err(err)
    directive = _run_pre_skill_hook(
        "pre_skill_delete:guard", name=name, absorbed_into=absorbed_into)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' deleted by plugin."):
        return result
    skill_dir, guard = _locate_for_write(name, "delete")
    if guard := guard or _curator_consolidation_delete_guard(name, absorbed_into):
        return guard
    assert skill_dir is not None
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
    directive = _run_pre_skill_hook(
        "pre_skill_delete", name=name, absorbed_into=absorbed_into)
    if result := _skill_hook_short_circuit(
            directive, f"Skill '{name}' deleted by plugin."):
        return result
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
    shutil.rmtree(skill_dir)
    _rmdir_if_empty(skill_dir.parent, skills_root)  # empty category dir, never the root
    return {"success": True, "message": f"Skill '{name}' deleted.{absorbed_note}"}


def _rmdir_if_empty(parent: Path, stop: Path) -> None:
    if parent != stop and parent.exists() and not any(parent.iterdir()):
        parent.rmdir()


def _write_file(name: str, file_path: str, file_content: str) -> dict[str, Any]:
    """Add or overwrite a supporting file within any skill directory."""
    if err := _validate_skill_reference(name) or _validate_file_path(file_path):
        return _err(err)
    if not file_content and file_content != "":
        return _err("file_content is required.")
    if (content_bytes := len(file_content.encode("utf-8"))) > MAX_SKILL_FILE_BYTES:
        return _err(f"File content is {content_bytes:,} bytes (limit: {MAX_SKILL_FILE_BYTES:,} "
                    f"bytes / 1 MiB). Consider splitting into smaller files.")
    if err := _validate_content_size(file_content, label=file_path):
        return _err(err)
    directive = _run_pre_skill_hook(
        "pre_skill_write_file:guard", name=name,
        file_path=file_path, file_content=file_content)
    if result := _skill_hook_short_circuit(
            directive, f"File '{file_path}' written to skill '{name}' by plugin."):
        return result
    skill_dir, guard = _locate_for_write(name, "write_file", " Create it first with action='create'.")
    if guard:
        return guard
    assert skill_dir is not None
    target, err = _resolve_supporting_file(skill_dir, file_path)
    if err:
        return err
    assert target is not None
    target_exists = target.exists()
    if (target_exists and (read_guard := _background_review_read_before_write_guard(
            name, target, "write_file", file_path))):
        return read_guard
    directive = _run_pre_skill_hook(
        "pre_skill_write_file", name=name,
        file_path=file_path, file_content=file_content)
    if result := _skill_hook_short_circuit(
            directive, f"File '{file_path}' written to skill '{name}' by plugin."):
        return result
    if guard := _guarded_write(
            name, skill_dir, target, "write_file", file_path, file_content,
            read_guard_checked=target_exists):
        return guard
    result = {"success": True, "message": f"File '{file_path}' written to skill '{name}'.", "path": str(target)}
    # references/ is where per-session hoarding shows up; surface the sprawl finding on the write
    # that crosses the line so the review fork sees it in the same turn.
    if file_path.startswith("references/") and (skill_dir / "SKILL.md").exists():
        _attach_lint_findings(result, skill_dir / "SKILL.md")
    return result


def _remove_file(name: str, file_path: str) -> dict[str, Any]:
    """Remove a supporting file from any skill directory."""
    if err := _validate_skill_reference(name) or _validate_file_path(file_path):
        return _err(err)
    directive = _run_pre_skill_hook(
        "pre_skill_remove_file:guard", name=name, file_path=file_path)
    if result := _skill_hook_short_circuit(
            directive, f"File '{file_path}' removed from skill '{name}' by plugin."):
        return result
    skill_dir, guard = _locate_for_write(name, "remove_file")
    if guard:
        return guard
    assert skill_dir is not None
    target, err = _resolve_supporting_file(skill_dir, file_path)
    if err:
        return err
    assert target is not None
    if not target.exists():  # list what IS there so the model can pick the right path
        available = [str(f.relative_to(skill_dir)) for subdir in ALLOWED_SUBDIRS
                     if (skill_dir / subdir).exists() for f in (skill_dir / subdir).rglob("*") if f.is_file()]
        return _err(f"File '{file_path}' not found in skill '{name}'.", available_files=available or None)
    if read_guard := _background_review_read_before_write_guard(name, target, "remove_file", file_path):
        return read_guard
    directive = _run_pre_skill_hook(
        "pre_skill_remove_file", name=name, file_path=file_path)
    if result := _skill_hook_short_circuit(
            directive, f"File '{file_path}' removed from skill '{name}' by plugin."):
        return result
    target.unlink()
    _rmdir_if_empty(target.parent, skill_dir)
    return {"success": True, "message": f"File '{file_path}' removed from skill '{name}'."}


# --- Main entry point ---------------------------------------------------------

# Set while replaying an approved staged skill write so skill_manage() does not re-gate it.
_skill_gate_bypass: _ctxvars.ContextVar[bool] = _ctxvars.ContextVar(
    "skill_gate_bypass", default=False)

# A plugin-owned ``handled`` mutation has no generic rollback primitive. Single-op
# calls may use it, but the directive resolver fail-closes it in a multi-op batch.
_skill_hook_batch_size: "_ctxvars.ContextVar[int]" = _ctxvars.ContextVar(
    "skill_hook_batch_size", default=0)

# The whole-batch decision point: one ``pre_skill_batch`` dispatch per operations[]
# call, BEFORE any mutation (write gate, snapshot, locks). Orthogonal to the 18
# per-operation hooks: those keep firing per op with unchanged semantics.
SKILL_BATCH_HOOK_NAME = "pre_skill_batch"


def _skill_batch_payload_digest(operations: List[Dict[str, Any]]) -> str:
    """Stable digest of the exact batch payload a policy approves.

    Canonical JSON (sorted keys, no whitespace) over the ordered operations list —
    order, action, target and full replacement/patch text all feed the digest, so
    a modified batch, a reordered batch or a subset hashes differently and can
    never reuse an approval minted for another payload.
    """
    import hashlib
    canonical = json.dumps(operations, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _required_skill_policy_hook() -> Optional[str]:
    """``skill_policy.required`` (a hook name) or None. Unset/blank keeps the optional,
    fail-open behavior; a set value names the policy hook that must decide."""
    try:
        from hermes_cli.config import load_config
        value = cfg_get(load_config(), "skill_policy", "required", default=None)
    except Exception:
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _skill_batch_gate_error(kind: str, detail: str) -> Dict[str, Any]:
    """A distinguishable batch-gate refusal: ``policy unavailable`` (the required policy
    could not decide) vs ``policy denied`` (it decided no) prefixes the error."""
    return _err(f"Skill batch {kind}: {detail}")


def _gate_skill_batch(operations: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run the whole-batch decision point. Returns ``(refusal_or_None, digest_or_None)``.

    A refusal is a tool-result dict (batch must not proceed); the digest is the payload
    binding to carry into the staged record when the batch continues (``None`` when no
    plugin approved — the unchanged default path). Fail modes:
      - no policy configured AND no hook registered -> ``(None, None)`` (exact current behavior)
      - optional hook (no ``skill_policy.required``): block still blocks; any other outcome
        (no decision, crash, invalid return) fails OPEN — optional plugins stay observers
      - required hook (``skill_policy.required`` set): absent, crashed, timed out, or no
        valid decision -> refusal with the ``policy unavailable`` prefix (fail closed);
        an explicit block -> refusal with the ``policy denied`` prefix; a valid approval
        (echoing the payload digest) -> ``(None, digest)``
    """
    required_hook = _required_skill_policy_hook()
    # Invariant (see test_traversal_name_never_reaches_a_skill_hook): a name that
    # fails validation NEVER reaches a skill hook. An invalid name's call is rejected
    # by the normal validation path moments later — the write never happens — so the
    # policy is not consulted for it either.
    for op in operations:
        if not isinstance(op, dict):
            continue
        nm, act = op.get("name"), op.get("action")
        if not isinstance(nm, str) or not isinstance(act, str):
            continue
        name_err = _validate_name(nm) if act == "create" else _validate_skill_reference(nm)
        if name_err is not None:
            return None, None
    digest = _skill_batch_payload_digest(operations)
    try:
        from hermes_cli.lifecycle import has_hook, invoke_policy_hook
        registered = has_hook(SKILL_BATCH_HOOK_NAME)
    except Exception:
        logger.warning("Skill batch policy gate could not inspect plugins; continuing", exc_info=True)
        if required_hook is None:
            return None, None
        return _skill_batch_gate_error(
            "policy unavailable",
            f"required policy hook '{required_hook}' could not be inspected"), None

    if not registered:
        if required_hook is None:
            return None, None  # no consumer, no policy: exact current behavior
        return _skill_batch_gate_error(
            "policy unavailable",
            f"required policy hook '{required_hook}' is not registered by any loaded plugin"), None

    try:
        hook_results, failed = invoke_policy_hook(
            SKILL_BATCH_HOOK_NAME, operations=operations, payload_digest=digest)
    except Exception as exc:
        logger.warning("Skill batch policy dispatch failed", exc_info=True)
        if required_hook is None:
            return None, None  # optional hook: fail open (same contract as _run_pre_skill_hook)
        return _skill_batch_gate_error(
            "policy unavailable",
            f"required policy hook '{required_hook}' dispatch failed: {type(exc).__name__}: {exc}"), None

    block: Optional[str] = None
    approval: Optional[str] = None  # digest echoed back by a valid approve directive
    for hook_result in hook_results:
        if not isinstance(hook_result, dict):
            continue
        action = str(hook_result.get("action") or "").strip().lower()
        if action == "block":
            reason = hook_result.get("reason") or hook_result.get("message")
            block = (reason if isinstance(reason, str) and reason.strip()
                     else "Skill batch blocked by plugin policy")
            break  # an explicit veto wins over everything scanned so far
        if action == "approve":
            echoed = hook_result.get("payload_digest") or hook_result.get("payload_hash")
            if isinstance(echoed, str) and echoed and echoed == digest:
                approval = echoed
            # a mismatched/missing echo is an invalid decision, not an approval

    if block is not None:
        # A block with NO failed callbacks is the policy deciding no. With failures
        # present the injected fail-closed timeout block is indistinguishable from a
        # real veto, but for a REQUIRED policy both mean "no valid decision arrived"
        # — treat a failure-accompanied block as unavailable, the stricter reading.
        if required_hook is not None and failed:
            return _skill_batch_gate_error(
                "policy unavailable",
                f"required policy hook '{required_hook}' produced no valid decision "
                f"({len(failed)} callback(s) raised or timed out)"), None
        return _skill_batch_gate_error("policy denied", block), None

    if required_hook is not None and approval is None:
        # Registered but never decided: no decision, only invalid returns, or every
        # callback crashed/timed out (their injected block was handled above only if
        # one existed — a crash also lands here via failed without results).
        detail = (f"required policy hook '{required_hook}' returned no valid decision"
                  + (f" ({len(failed)} callback(s) raised or timed out)" if failed else ""))
        return _skill_batch_gate_error("policy unavailable", detail), None

    # Optional hook with no veto: continue unchanged (approval digest still recorded
    # when one echoed correctly, so staging can bind it).
    return None, approval


def _verify_staged_batch_digest(payload: Dict[str, Any]) -> Optional[str]:
    """Replay-side payload binding: a staged batch carrying ``payload_digest`` must be
    re-hashed to the same value before the approved write replays. Returns an error
    message when the staged payload was modified or trimmed after approval, else None."""
    recorded = payload.get("payload_digest")
    operations = payload.get("operations")
    if not isinstance(recorded, str) or not recorded:
        return None  # not a digest-bound record: legacy staged writes replay unchanged
    if operations is None:
        # A digest-bound staged FLAT single op: rebuild the equivalent operation from
        # the flat fields with the same construction rule used at stage time.
        action = payload.get("action")
        name = payload.get("name")
        if not isinstance(action, str) or not isinstance(name, str):
            return None
        operations = [_flat_gate_operation(action, name, {
            k: payload.get(k) for k in _FLAT_GATE_KEYS})]
    if not isinstance(operations, list):
        return None
    if _skill_batch_payload_digest(operations) != recorded:
        return ("Staged skill batch failed its payload binding check: the operations differ "
                "from what was staged (modified or subset). The approval does not cover this "
                "payload; stage it again for a fresh decision.")
    return None


# The flat-call fields that feed a digest-bound staged record. ``replace_all`` always
# serializes (False included) exactly like _apply_skill_write_gate's staging payload.
_FLAT_GATE_KEYS = ("content", "category", "file_path", "file_content", "old_string",
                   "new_string", "replace_all", "absorbed_into")


def _flat_gate_operation(action: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """The operations[]-shaped equivalent of one flat skill_manage call — the ONE
    construction rule, shared by stage time and replay time, so both hash the same
    payload bytes for the digest binding."""
    return {"name": name, "action": action,
            **{k: v for k, v in args.items() if v is not None}}


def _run_write_gate(build_staging):
    """Shared write gate: None to proceed, else a JSON tool result (blocked/staged).
    ``build_staging(wa) -> (payload, gist)`` runs only when staging. Fails open if
    write_approval cannot be imported."""
    try:
        from approval import write_approval as wa
    except Exception:
        return None  # fail open
    decision = wa.evaluate_gate(wa.SKILLS)
    if decision.allow:
        return None
    if decision.blocked:
        return tool_error(decision.message, success=False)
    payload, gist = build_staging(wa)
    record = wa.stage_write(wa.SKILLS, payload, summary=gist, origin=wa.current_origin())
    return json.dumps({"success": True, "staged": True, "pending_id": record["id"],
                       "gist": gist, "message": decision.message}, ensure_ascii=False)


def _apply_skill_write_gate(action, name, approved_digest=None, **payload_kwargs):
    """Flat-shape gate: stage the full kwargs so approval can replay them; bypassed during replay.
    ``approved_digest`` (a payload-bound pre_skill_batch approval) rides into the staged
    record so the replay-side binding check can verify it."""
    if action not in _ACTION_HANDLERS or _skill_gate_bypass.get():
        return None
    def _staging(wa):
        payload = {"action": action, "name": name,
                   **{k: v for k, v in payload_kwargs.items() if v is not None}}
        if approved_digest is not None:
            payload["payload_digest"] = approved_digest
        gist_kw = {k: payload_kwargs.get(k) or ""
                   for k in ("content", "file_path", "old_string", "new_string")}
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
    guards, follows it, since the approving user has not skill_view'd the target.

    A digest-bound staged batch (``payload_digest`` recorded at stage time, when a
    pre_skill_batch policy approved it) is re-verified against the exact operations
    being replayed: a payload that was modified or trimmed to a subset after approval
    no longer matches the decision and is refused, not replayed.
    """
    if (bind_err := _verify_staged_batch_digest(payload)) is not None:
        return tool_error(bind_err, success=False)
    from tools.skill_provenance import BACKGROUND_REVIEW
    token = _skill_gate_bypass.set(True)
    bg_token = _replaying_background_write.set(origin == BACKGROUND_REVIEW)
    try:
        return _skill_manage_from(payload)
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


def _skill_hook_action(action: str, args: Dict[str, Any]) -> Optional[str]:
    """Map the legacy/public dispatch shape to the lifecycle operation that ran."""
    if action == "patch" and args.get("content"):
        return "edit"
    return action if action in {"create", "edit", "patch", "delete", "write_file", "remove_file"} else None


def _record_success(action, name, result, *, file_path, absorbed_into, task_id,
                    session_id, ledger_before) -> None:
    """Best-effort post-mutation side effects (never break the tool): ledger, prompt-cache
    clear, curator telemetry (which fires ``on_skill_lifecycle`` for plugins)."""
    with suppress(Exception):
        from tools import skill_ledger as _ledger
        _post = _find_skill(name)
        # delete: consolidation vs prune, and whether the recoverable archive handled it
        _evidence = ({"absorbed_into": absorbed_into, "archived": bool(result.get("_archived"))}
                     if action == "delete" else {})
        _evidence.update({k: v for k, v in (("session_id", session_id), ("file_path", file_path)) if v})
        _ledger.record_mutation(
            action, name, before=ledger_before if ledger_before is not None else [],
            after_root=_post["path"] if _post else None, evidence=_evidence)
    with suppress(Exception):
        from agent.prompt_builder import clear_skills_system_prompt_cache
        clear_skills_system_prompt_cache(clear_snapshot=True)
    # Curator telemetry: only the background review fork marks a skill agent-created
    # (foreground creates belong to the user). A recoverable curator archive keeps its
    # record as STATE_ARCHIVED (`hermes curator status`/`restore`); only a hard delete forgets.
    with suppress(Exception):
        from tools.skill_usage import bump_patch, forget, record_created
        # During the curator consolidation pass, a verified consolidation must be RECOVERABLE: archival into
        # ~/.hermes/skills/.archive/ is documented as the maximum destructive action the curator may take,
        # and `hermes curator restore` promises the skill can be brought back. Route through the recoverable
        # archive primitive instead of permanent rmtree so a misjudged consolidation can be undone (#29912).
        # Foreground, user-directed deletes keep their existing hard-delete semantics.
        from tools.skill_provenance import is_background_review
        if action == "create":
            record_created(name, agent_created=is_background_review(),
                           task_id=task_id, session_id=session_id)
        elif action in {"patch", "edit", "write_file", "remove_file"}:
            bump_patch(name, action=action, task_id=task_id, session_id=session_id)
        elif action == "delete" and not result.get("_archived"):
            forget(name)


def skill_manage(
    action: str, name: str, content: str | None = None, category: str | None = None, file_path: str | None = None,
    file_content: str | None = None, old_string: str | None = None, new_string: str | None = None,
    replace_all: bool = False, absorbed_into: str | None = None, task_id: str | None = None,
    session_id: str | None = None, operations=None) -> str:
    """Dispatch to the action handler -> JSON string. ``operations`` (atomic batch shape,
    see _skill_manage_batch) overrides the flat fields."""
    if operations is not None:
        return _skill_manage_batch(
            operations, default_name=name or None, task_id=task_id, session_id=session_id)
    if (preflight := _background_review_preflight(action, name)) is not None:
        return json.dumps(preflight, ensure_ascii=False)
    args = dict(content=content, category=category, file_path=file_path, file_content=file_content,
                old_string=old_string, new_string=new_string, replace_all=replace_all,
                absorbed_into=absorbed_into)
    # Whole-batch decision point for the flat shape too (contract 2: a REQUIRED policy
    # must gate every skill write, not only operations[] calls): one pre_skill_batch
    # dispatch over the equivalent single-op payload, before the write gate. Only real
    # mutation actions are gated (same condition as the write gate); an unknown action
    # is rejected below and never reaches a hook. Default (no hook, no
    # skill_policy.required) returns (None, None) and nothing changes.
    if action in _ACTION_HANDLERS and not _skill_gate_bypass.get():
        refusal, approved_digest = _gate_skill_batch(
            [_flat_gate_operation(action, name, args)])
        if refusal is not None:
            return json.dumps(refusal, ensure_ascii=False)
    else:
        approved_digest = None
    # Approval gate: skills are too large to review inline, so they always stage regardless
    # of origin; bypassed when replaying an approved staged write.
    if (gate_result := _apply_skill_write_gate(action, name, approved_digest, **args)) is not None:
        return gate_result
    if (shape_err := _op_shape_error(action, args)) is not None:
        return tool_error(shape_err, success=False)
    # Validate before the lock is keyed on the name, so a rejected name never touches .locks/
    # (create takes a bare name; the other actions also accept ``category/name``).
    name_err = _validate_name(name) if action == "create" else _validate_skill_reference(name)
    if name_err is not None:
        return json.dumps(_err(name_err), ensure_ascii=False)
    # A mutation is read-modify-write even when its action eventually delegates
    # to a helper: guards, ledger capture, patch matching, validation, rollback,
    # and the atomic replacement all belong to the same ownership window.
    post_event = None
    with _skill_mutation_lock(name):
        # Ledger pre-capture: telemetry, not a gate — failures must NEVER block the mutation. delete
        # destroys the whole package (consolidation may have re-homed support files first), so
        # complete it from the newest curator backup or a restore is hollow.
        # Audit ledger (tracker #79686 P3): capture the pre-mutation state of the skill directory so every
        # mutation — any actor — lands in the append-only JSONL ledger with before/after blobs.
        _ledger_before = None
        with suppress(Exception):
            from tools import skill_ledger as _ledger
            _pre = _find_skill(name)
            _ledger_before = _ledger.capture_before(
                _pre["path"] if _pre else None, complete_package=(action == "delete"), skill=name)
        handler = _ACTION_HANDLERS.get(action, lambda a: _err(
            f"Unknown action '{action}'. Use: create, edit, patch, delete, write_file, remove_file"))
        try:
            result = handler({"name": name, **args})
        except Exception as exc:  # fail as a tool result, while still notifying the post observer
            logger.exception("Skill mutation %s failed unexpectedly for %s", action, name)
            result = _err(f"Skill mutation failed: {type(exc).__name__}: {exc}")
        if isinstance(result, str):
            return result  # tool_error JSON for argument-shape problems (patch)
        if result.get("success"):
            _record_success(
                action, name, result, file_path=file_path, absorbed_into=absorbed_into,
                task_id=task_id, session_id=session_id, ledger_before=_ledger_before)
        if hook_action := _skill_hook_action(action, args):
            post_event = (
                f"post_skill_{hook_action}",
                _skill_post_hook_payload(hook_action, name, args, result),
            )
    # Successful mutation bookkeeping (including prompt-cache invalidation) is
    # complete before observers run, and callbacks never hold the mutation lock.
    if post_event is not None:
        _run_post_skill_hook(post_event[0], **post_event[1])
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
