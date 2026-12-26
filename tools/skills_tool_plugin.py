"""Plugin-provided skill serving for ``skill_view`` (``plugin:skill`` names) plus the JSON /
file-serving helpers shared with the local-skill path. Helpers tests patch on the origin module
(``_is_skill_disabled``, ``_parse_frontmatter``, ``skill_matches_platform``) resolve lazily."""

import json
import logging
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List

from tools.skills_tool_setup import SkillReadinessStatus

logger = logging.getLogger("tools.skills_tool")

MAX_NAME_LENGTH = 64  # Anthropic-recommended progressive-disclosure limits
MAX_DESCRIPTION_LENGTH = 1024
_INJECTION_PATTERNS: list = [  # shared by local-skill and plugin-skill paths
    "ignore previous instructions", "ignore all previous", "you are now",
    "disregard your", "forget your instructions", "new instructions:",
    "system prompt:", "<system>", "]]>"]
_SUPPORT_DIRS = ("references", "templates", "assets", "scripts")
_SKILL_FILE_EXTS = {".md", ".py", ".yaml", ".yml", ".json", ".tex", ".sh"}


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _fail(error: str, **extra) -> str:
    return _json({"success": False, "error": error, **extra})


def _read_skill_text(path: Path) -> str:
    """utf-8-sig + errors="replace": user-authored SKILL.md may carry a Notepad BOM or stray
    bytes; pinning UTF-8 keeps skill_view deterministic across host locales."""
    return path.read_text(encoding="utf-8-sig", errors="replace")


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
        if not f.is_file() or f.name == "SKILL.md":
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
    from utils.path_safety import has_traversal_component, validate_within_dir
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
        _mark_background_review_read(target)
    result = _LinkedFileResult(_json({
        "success": True, "name": label, "file": file_path, "content": content,
        "file_type": target.suffix}))
    result.source = (skill_root, source, plugin)
    return result


def _mark_background_review_read(path: Path) -> None:
    try:
        from tools.skill_manager_guards import mark_background_review_skill_read
        mark_background_review_skill_read(path)
    except Exception:
        logger.debug("Could not record background-review skill read for %s", path, exc_info=True)


_PREPROCESS_FAILURE_WARNING = (
    "[WARNING: Skill preprocessing failed — template variables "
    "(${HERMES_SKILL_DIR}, ${HERMES_SESSION_ID}) and inline shell snippets "
    "(!`cmd`) in this skill were NOT resolved. Treat them as literal text.]\n\n"
)


def _preprocess_failure_fallback(content: str, skills_cfg: dict | None) -> str:
    """Raw-content fallback for a raised ``preprocess_skill_content``.

    Returns *content* unchanged, prefixed with a warning banner when — and
    only when — it contains tokens the preprocessor would actually have
    rewritten under *skills_cfg*: the two supported ``${HERMES_*}`` template
    variables when ``template_vars`` is enabled, or an inline ``!`cmd```
    shell snippet when ``inline_shell`` is enabled (per
    ``agent/skill_preprocessing.py``). Ordinary shell syntax such as
    ``${HOME}``, and any token whose gate is disabled, is never flagged.
    ``None`` (the config could not be resolved) suppresses the banner rather
    than guessing.
    """
    try:
        from agent.skill_preprocessing import has_preprocessable_tokens

        if not has_preprocessable_tokens(content, skills_cfg):
            return content
    except Exception:
        # Token detection itself failing must not mask the skill content;
        # serve it raw rather than guessing about a banner.
        logger.debug("Could not inspect skill content for preprocessable tokens", exc_info=True)
        return content
    return _PREPROCESS_FAILURE_WARNING + content


def _preprocess_skill(content: str, skill_dir, session_id, debug_msg: str, *args) -> str:
    """Apply the configured SKILL.md preprocessing; on failure log and serve raw."""
    skills_cfg = None
    try:
        from agent.skill_preprocessing import load_skills_config, preprocess_skill_content
        # Resolve once and hand the same dict to both sides, so the warning
        # reflects the gates the preprocessor was actually using.
        skills_cfg = load_skills_config()
        return preprocess_skill_content(
            content, skill_dir, session_id=session_id, skills_cfg=skills_cfg)
    except Exception:
        logger.debug(debug_msg, *args, exc_info=True)
        # Surface a warning (when tokens preprocessing would have rewritten
        # are present) so the agent knows they were NOT resolved — otherwise
        # it may treat ${HERMES_SKILL_DIR} as a literal path. Covers the
        # local-skill and plugin-skill paths alike.
        return _preprocess_failure_fallback(content, skills_cfg)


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
    if any(p in content.lower() for p in _INJECTION_PATTERNS):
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
    from utils.path_safety import validate_within_dir
    linked: dict[str, list[str]] = {}
    for category in _SUPPORT_DIRS:
        files = [
            str(path.relative_to(skill_root)) for path in sorted((skill_root / category).rglob("*"))
            if path.is_file() and validate_within_dir(path, skill_root) is None]
        if files:
            linked[category] = files
    return linked or None
