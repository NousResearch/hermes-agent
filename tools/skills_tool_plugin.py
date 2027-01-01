"""Plugin-provided skill serving for ``skill_view`` (``plugin:skill`` names) plus the JSON /
file-serving helpers shared with the local-skill path. Helpers tests patch on the origin module
(``_is_skill_disabled``, ``_parse_frontmatter``, ``skill_matches_platform``) resolve lazily."""

import json
import logging
import re
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List

from tools.skill_manager_guards import background_review_digest
from tools.skills_tool_setup import SkillReadinessStatus
from utils.files import read_regular_text
from utils.path_safety import has_traversal_component, validate_within_dir

logger = logging.getLogger("tools.skills_tool")

MAX_NAME_LENGTH = 64  # Anthropic-recommended progressive-disclosure limits
MAX_DESCRIPTION_LENGTH = 1024
_INJECTION_PATTERNS: list = [  # shared by local-skill and plugin-skill paths
    "ignore previous instructions", "ignore all previous", "you are now",
    "disregard your", "forget your instructions", "new instructions:",
    "system prompt:", "<system>", "]]>"]
# The literals above only match verbatim, so one extra word or space slips past ("ignore ALL prior
# instructions", "forget your  original  instructions"; CVE-2026-10220). These are the same phrases with
# up to four filler words and any whitespace between the words.
_FILLER = r"(?:\w+\s+){0,4}"
_RULES_NOUN = r"(?:instructions?|rules|guidelines|directions|prompts?)\b"
_INJECTION_REGEXES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    rf"\bignore\s+{_FILLER}(?:previous|prior|above|earlier|all)\s+{_FILLER}{_RULES_NOUN}",
    r"\byou\s+are\s+(?:\w+\s+){0,2}now\b",
    rf"\b(?:disregard|forget)\s+{_FILLER}(?:your|all|any|previous|prior|the)\s+{_FILLER}{_RULES_NOUN}",
    r"\bnew\s+(?:\w+\s+){0,2}instructions\s*:",
    r"\bsystem\s+prompt\s*:",
    r"<\s*system\s*>",
))
# Every literal with any run of whitespace where it has a space, matched against lowercased text. This covers
# the literals that end before a noun ("ignore all previous", "disregard your"), which the forms above need.
_INJECTION_SPACED = tuple(re.compile(r"\s+".join(re.escape(word) for word in p.split())) for p in _INJECTION_PATTERNS)
_SUPPORT_DIRS = ("references", "templates", "assets", "scripts")
_SKILL_FILE_EXTS = {".md", ".py", ".yaml", ".yml", ".json", ".tex", ".sh"}


def _has_injection_pattern(content: str) -> bool:
    """skill_view's prompt-injection heuristic (local and plugin skills): the literal phrases and their
    word- and whitespace-tolerant forms. It runs on every view, so it stays a handful of bounded regexes
    (about 10 ms on a 70 KB SKILL.md); the install-time Skills Guard table costs ten times that per view."""
    lowered = content.lower()
    return (any(p in lowered for p in _INJECTION_PATTERNS) or any(rx.search(lowered) for rx in _INJECTION_SPACED)
            or any(rx.search(content) for rx in _INJECTION_REGEXES))


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _fail(error: str, **extra) -> str:
    return _json({"success": False, "error": error, **extra})


def _read_skill_text(path: Path) -> str:
    """utf-8-sig + errors="replace": user-authored SKILL.md may carry a Notepad BOM or stray
    bytes; pinning UTF-8 keeps skill_view deterministic across host locales."""
    return read_regular_text(path, errors="replace")


def _truncate_description(description: str) -> str:
    if len(description) <= MAX_DESCRIPTION_LENGTH:
        return description
    return description[: MAX_DESCRIPTION_LENGTH - 3] + "..."


def _safe_frontmatter(path: Path | None = None, *, content: str | None = None) -> dict[str, Any]:
    """Frontmatter of *path* (or of *content*), ``{}`` on any read/parse failure.
    Parses via ``tools.skills_tool._parse_frontmatter`` so test patches are honored."""
    from tools import skills_tool as _st
    with suppress(Exception):
        text = content if content is not None else (_read_skill_text(path) if path is not None else None)
        if text is None:
            return {}
        return _st._parse_frontmatter(text)[0]
    return {}


def _available_skill_files(skill_dir: Path) -> dict[str, list[str]]:
    """Non-SKILL.md files grouped by support dir (+ "other" for known source extensions
    elsewhere); empty groups dropped."""
    groups: dict[str, list[str]] = {}
    for f in skill_dir.rglob("*"):
        # A link that leaves the skill is not listed: _serve_skill_file refuses to read it.
        if not f.is_file() or f.name == "SKILL.md" or validate_within_dir(f, skill_dir):
            continue
        rel = f.relative_to(skill_dir).as_posix()
        top = rel.split("/", 1)[0] if "/" in rel else None
        if top in _SUPPORT_DIRS or f.suffix in _SKILL_FILE_EXTS:
            groups.setdefault(top if top in _SUPPORT_DIRS else "other", []).append(rel)
    return {k: groups[k] for k in (*_SUPPORT_DIRS, "other") if k in groups}


class _LinkedFileResult(str):
    """Carry the source to the repeat-view check without exposing it in the JSON."""

    source: tuple[Path, Path, str | None]


def _serve_skill_file(
    skill_root: Path, file_path: str, label: str, *, hint: str | None = None,
    list_available: bool = False, read_error_prefix: bool = False, mark_read: bool = False, plugin: str | None = None) -> str:
    """Serve one linked file from a skill directory as a skill_view JSON result. ``hint``
    decorates traversal/containment errors; ``list_available`` adds the available-files listing
    on not-found (local); ``read_error_prefix`` wraps non-decode read errors (plugin) instead
    of propagating to the caller's handler."""
    extra = {"hint": hint} if hint else {}
    if has_traversal_component(file_path):
        return _fail("Path traversal ('..') is not allowed.", **extra)
    target = skill_root / file_path
    try:
        source = target.resolve()
    except (OSError, ValueError) as exc:
        return _fail(f"Path escapes allowed directory: {exc}", **extra)
    if path_error := validate_within_dir(source, skill_root):
        return _fail(path_error, **extra)
    # is_file(), not exists(): a bare directory must take the not-found branch.
    if not source.is_file():
        listing = {} if not list_available else {
            "available_files": _available_skill_files(skill_root),
            "hint": "Use one of the available file paths listed above"}
        return _fail(f"File '{file_path}' not found in skill '{label}'.", **listing)
    seen = background_review_digest(source) if mark_read else None
    try:
        content = _read_skill_text(source)
    except UnicodeDecodeError:
        result = _LinkedFileResult(_json({
            "success": True, "name": label, "file": file_path, "is_binary": True,
            "content": f"[Binary file: {target.name}, size: {source.stat().st_size} bytes]"}))
        result.source = (skill_root, source, plugin)
        return result
    except Exception as exc:
        if not read_error_prefix:
            raise
        return _fail(f"Failed to read '{file_path}': {exc}")
    if mark_read:
        _mark_background_review_read(target, seen)
    result = _LinkedFileResult(_json({
        "success": True, "name": label, "file": file_path, "content": content,
        "file_type": target.suffix}))
    result.source = (skill_root, source, plugin)
    return result


def _mark_background_review_read(path: Path, digest: str | None = None) -> None:
    try:
        from tools.skill_manager_guards import mark_background_review_skill_read
        mark_background_review_skill_read(path, digest)
    except Exception:
        logger.debug("Could not record background-review skill read for %s", path, exc_info=True)


def _preprocess_skill(content: str, skill_dir, session_id, debug_msg: str, *args) -> str:
    """Apply the configured SKILL.md preprocessing; on failure log and serve raw."""
    try:
        from agent.skill_preprocessing import preprocess_skill_content
        return preprocess_skill_content(content, skill_dir, session_id=session_id)
    except Exception:
        logger.debug(debug_msg, *args, exc_info=True)
        return content


def _serve_plugin_skill(
    skill_md: Path, namespace: str, bare: str, file_path: str | None = None, *,
    preprocess: bool = True, session_id: str | None = None) -> str:
    """Read a plugin-provided skill, apply guards, return JSON."""
    from hermes_cli.plugins import _get_disabled_plugins, get_plugin_manager
    from hermes_cli.plugins_content import plugin_skill_owners
    from tools import skills_tool as _st
    qualified_name = f"{namespace}:{bare}"
    if disabled := sorted(plugin_skill_owners(get_plugin_manager(), qualified_name) & _get_disabled_plugins()):
        return _fail(f"Plugin '{disabled[0]}' is disabled. Re-enable with: hermes plugins enable {disabled[0]}")
    try:
        content = _read_skill_text(skill_md)
    except Exception as e:
        return _fail(f"Failed to read skill '{qualified_name}': {e}")
    parsed_frontmatter = _safe_frontmatter(content=content)
    if _st._is_skill_disabled(qualified_name):
        return _fail(f"Skill '{qualified_name}' is disabled.")
    if not _st.skill_matches_platform(parsed_frontmatter):
        return _fail(f"Skill '{qualified_name}' is not supported on this platform.",
                     readiness_status=SkillReadinessStatus.UNSUPPORTED.value)
    if file_path:
        return _serve_skill_file(skill_md.parent, file_path, qualified_name, read_error_prefix=True, plugin=qualified_name)
    if _has_injection_pattern(content):
        logger.warning(
            "Plugin skill '%s:%s' contains patterns that may indicate prompt injection", namespace, bare)
    banner = ""
    with suppress(Exception):  # bundle-context banner: sibling skills of the same plugin
        siblings = [s for s in get_plugin_manager().list_plugin_skills(namespace) if s != bare]
        banner = f"[Bundle context: This skill is part of the '{namespace}' plugin." + (
            f"\nSibling skills: {', '.join(siblings)}.\nUse qualified form to invoke siblings "
            f"(e.g. {namespace}:{siblings[0]})." if siblings else "") + "]\n\n"
    rendered_content = content if not preprocess else _preprocess_skill(
        content, skill_md.parent, session_id, "Could not preprocess plugin skill %s:%s",
        namespace, bare)
    return _json({
        "success": True, "name": qualified_name, "content": banner + rendered_content,
        "description": _truncate_description(str(parsed_frontmatter.get("description", ""))),
        "linked_files": _plugin_skill_linked_files(skill_md.parent),
        "readiness_status": SkillReadinessStatus.AVAILABLE.value,
        "skill_dir": str(skill_md.parent)})


def _plugin_skill_linked_files(skill_root: Path) -> dict[str, list[str]] | None:
    linked: dict[str, list[str]] = {}
    for category in _SUPPORT_DIRS:
        files = [
            str(path.relative_to(skill_root)) for path in sorted((skill_root / category).rglob("*"))
            if path.is_file() and validate_within_dir(path, skill_root) is None]
        if files:
            linked[category] = files
    return linked or None
