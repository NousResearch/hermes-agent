"""Project-scoped skill filtering, dense index formats and the skills prompt snapshot.

Split out of ``agent/prompt_builder.py`` to keep that module under its size ratchet.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from hermes_constants import get_hermes_home

from agent.skill_utils import (
    find_project_root,
    get_skill_desc_limit,
    is_project_root_trusted,
    iter_skill_index_files,
    parse_frontmatter,
)

logger = logging.getLogger(__name__)

# v2 added org provenance fields (org_id/org_author); v4 adds ``rel`` (SKILL.md path relative to its root) for
# duplicate-name resolution; v5 stores descriptions clipped at a word boundary; v7 stores ``platforms`` as the
# matcher reads it; v8 adds ``environments``; the keyword index stores ``tags`` in the same payload. Older
# snapshots are rebuilt.
_SKILLS_SNAPSHOT_VERSION = 8


def _skills_prompt_snapshot_path() -> Path:
    return get_hermes_home() / ".skills_prompt_snapshot.msgpack"


def _skills_prompt_snapshot_path_json() -> Path:
    """Legacy JSON fallback path (version 1)."""
    return get_hermes_home() / ".skills_prompt_snapshot.json"


def _read_snapshot(path: Path) -> Optional[dict]:
    """Read snapshot, trying msgpack first then JSON fallback."""
    try:
        import msgpack
    except ImportError:
        msgpack = None
    if msgpack is not None:
        try:
            with open(path, "rb") as f:
                return msgpack.unpackb(f.read(), raw=False)
        except Exception:
            logger.debug("Could not read msgpack skills snapshot %s", path, exc_info=True)
    json_path = _skills_prompt_snapshot_path_json()
    if json_path.exists():
        try:
            import json
            return json.loads(json_path.read_text(encoding="utf-8-sig"))
        except Exception:
            logger.debug("Could not read JSON skills snapshot %s", json_path, exc_info=True)
    return None


def _write_snapshot(path: Path, payload: dict) -> None:
    """Write snapshot as msgpack binary."""
    import msgpack
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(msgpack.packb(payload))
    tmp.rename(path)


def _write_skills_snapshot(
    path: Path,
    manifest: dict[str, list[int | str]],
    skill_entries: list[dict],
    category_descriptions: dict[str, str],
) -> None:
    """Persist skill metadata to disk for fast cold-start reuse."""
    payload = {
        "version": _SKILLS_SNAPSHOT_VERSION,
        "desc_limit": get_skill_desc_limit(),
        "manifest": manifest,
        "skills": skill_entries,
        "category_descriptions": category_descriptions,
    }
    try:
        _write_snapshot(path, payload)
    except Exception:
        logger.debug("Could not write skills prompt snapshot: %s", path, exc_info=True)


def _read_category_descriptions(root: Path, log_fmt: str) -> dict[str, str]:
    """``description`` from every DESCRIPTION.md under *root*, keyed by category path."""
    found: dict[str, str] = {}
    for desc_file in iter_skill_index_files(root, "DESCRIPTION.md"):
        try:
            cat_desc = parse_frontmatter(desc_file.read_text(encoding="utf-8-sig"))[0].get("description")
            if cat_desc:
                rel = desc_file.relative_to(root)
                found["/".join(rel.parts[:-1]) if len(rel.parts) > 1 else "general"] = str(cat_desc).strip().strip("'\"")
        except Exception as e:  # health: allow BLE001 -- DESCRIPTION.md parse error is skipped per file
            logger.debug(log_fmt, desc_file, e)
    return found


def _skill_passes_project_filters(
    name: str,
    category: str,
    include_set: set[str] | None = None,
    exclude_set: set[str] | None = None,
    cats_include_set: set[str] | None = None,
    cats_exclude_set: set[str] | None = None,
    alt_name: str | None = None,
) -> bool:
    """Check whether a skill should appear given project-scoped filter sets.

    Positive filters (include_set / cats_include_set) use OR semantics:
    a skill passes if its name, alt_name, or category (including prefix
    matches) appears in include_set, OR its category matches
    cats_include_set.  If neither positive set is provided, everything
    passes by default.

    Negative filters (exclude_set / cats_exclude_set) use OR semantics:
    a skill is removed if its name, alt_name, or category (including
    prefix matches) appears in exclude_set, OR its category matches
    cats_exclude_set.
    """
    def matches_prefixes(cat_lower: str, values: set[str]) -> bool:
        cat_parts = cat_lower.split("/")
        return any("/".join(cat_parts[:i]) in values for i in range(1, len(cat_parts) + 1))

    name_lower = name.lower()
    alt_lower = alt_name.lower() if alt_name else None
    cat_lower = category.lower()
    if include_set or cats_include_set:
        included = bool(
            (include_set and (
                name_lower in include_set or cat_lower in include_set
                or (alt_lower and alt_lower in include_set)
                or matches_prefixes(cat_lower, include_set)
            ))
            or (cats_include_set and matches_prefixes(cat_lower, cats_include_set))
        )
        if not included:
            return False
    if exclude_set and (
        name_lower in exclude_set or cat_lower in exclude_set
        or (alt_lower and alt_lower in exclude_set)
        or matches_prefixes(cat_lower, exclude_set)
    ):
        return False
    if cats_exclude_set and matches_prefixes(cat_lower, cats_exclude_set):
        return False
    return True


_DENSE_INDEX_FORMATS = frozenset({"compact", "lazy", "tree", "keywords"})


def _render_dense_skills_index(
    skills_by_category: dict[str, list[tuple[str, str]]], index_format: str,
    skill_tags: dict[str, list[str]], category_descriptions: dict[str, str],
    compact_categories: frozenset[str] | None,
) -> str:
    """The project's configured dense ``index_format``: the same skills the full index lists, with its
    prose (and, except in ``compact``, its descriptions) dropped. Demoted categories keep every name —
    the model rediscovers skills through this index, not through skills_list."""
    rows: dict[str, dict[str, str]] = {}
    for category, entries in skills_by_category.items():
        for name, desc in sorted(entries, key=lambda x: x[0]):  # stable: first entry per name wins
            rows.setdefault(category, {}).setdefault(name, desc)
    if index_format == "keywords":
        lines_out = [
            "[Skills]|root: ~/.hermes/skills",
            "|IMPORTANT: Load with skill_view(name) when a skill matches. "
            "Stow after use (skill_manage action=stow). Patch if outdated.",
        ]
        for category in sorted(rows):
            parts = [f"{name}:{','.join(skill_tags[name][:3])}" if skill_tags.get(name) else name  # 3 tags max
                     for name in rows[category]]
            lines_out.append(f"|{category}:{{{'|'.join(parts)}}}")
        return "\n".join(lines_out) + "\n"
    if index_format == "tree":
        return "\n".join([
            "[Skills]|root: ~/.hermes/skills",
            "|IMPORTANT: Load with skill_view(name) when a skill matches. "
            "Stow after use (skill_manage action=stow). Patch if outdated.",
            *(f"|{category}:{{{','.join(rows[category])}}}" for category in sorted(rows)),
        ]) + "\n"
    if index_format == "lazy":
        joined = "\n".join(f"  {category}: {', '.join(rows[category])}" for category in sorted(rows))
        return (
            "## Skills (mandatory)\n"
            "Name-only index. Load with skill_view(name) to see full instructions. "
            "After using a skill, call skill_manage(action='stow', name='<skill>'). "
            "If a skill has issues, fix it with skill_manage(action='patch').\n"
            "\n"
            "<available_skills>\n"
            + joined + "\n"
            "</available_skills>\n"
            "\n"
            "Only proceed without loading a skill if genuinely none are relevant to the task."
        )
    demoted = frozenset(cat for cat in rows if cat.split("/", 1)[0] in (compact_categories or frozenset()))
    index_lines = []
    for category in sorted(rows):
        if category in demoted:
            index_lines.append(f"  {category} [names only]: {', '.join(rows[category])}")
            continue
        cat_desc = category_descriptions.get(category, "")
        index_lines.append(f"  {category}:{cat_desc}" if cat_desc else f"  {category}:")
        for name, desc in rows[category].items():
            index_lines.append(f"    {name}:{desc[:120] + '...' if len(desc) > 120 else desc}")
    return (
        "## Skills (mandatory)\n"
        "Compressed skill index. Load with skill_view(name) when a skill matches your task.\n"
        "After using a skill, call skill_manage(action='stow', name='<skill>') to mark it\n"
        "for compression. Skills contain specialized knowledge — load even for basic tasks.\n"
        "If a skill has issues, fix it with skill_manage(action='patch').\n"
        "\n"
        "<available_skills>\n"
        + "\n".join(index_lines) + "\n"
        "</available_skills>\n"
        "\n"
        "Only proceed without loading a skill if genuinely none are relevant to the task."
    )


# =========================================================================
# Project-scoped skill configuration from context files
# =========================================================================

_LIST_KEYS = {
    "include": "include",
    "exclude": "exclude",
    "categories.include": "categories_include",
    "categories.exclude": "categories_exclude",
}
_VALID_INDEX_FORMATS = ("compact", "full", "lazy", "tree", "keywords")


def _add_skill_items(result: dict, key: str, items: list[str]) -> None:
    if items:
        result.setdefault(key, []).extend(items)


def _clean_skill_items(raw: str) -> list[str]:
    return [s.strip().strip("'\"") for s in raw.split(",") if s.strip()]


def _yaml_list_items(lines: list[str], start: int) -> tuple[list[str], int]:
    items: list[str] = []
    j = start + 1
    while j < len(lines):
        next_line = lines[j].strip()
        list_m = re.match(r"-\s+(.+?)\s*$", next_line)
        if list_m:
            item = list_m.group(1).strip().strip("'\"")
            if item:
                items.append(item)
            j += 1
        elif not next_line:
            j += 1
        else:
            break
    return items, j


def _parse_skill_directive(line: str, i: int, lines: list[str], result: dict) -> tuple[bool, int]:
    for key, result_key in _LIST_KEYS.items():
        m = re.match(rf"skills?\.{re.escape(key)}:\s*\[(.+?)\]", line, re.IGNORECASE)
        if m:
            _add_skill_items(result, result_key, _clean_skill_items(m.group(1)))
            return True, i
    m = re.match(r"skills?\.index_format:\s*(\S+)", line, re.IGNORECASE)
    if m:
        fmt_val = m.group(1).strip().strip("'\"")
        if fmt_val in _VALID_INDEX_FORMATS:
            result["index_format"] = fmt_val
        else:
            logger.warning("Unknown skills.index_format '%s' — using 'full'", fmt_val)
        return True, i
    for key, result_key in _LIST_KEYS.items():
        if re.match(rf"skills?\.{re.escape(key)}:\s*$", line, re.IGNORECASE):
            items, j = _yaml_list_items(lines, i)
            _add_skill_items(result, result_key, items)
            return True, j - 1
    return False, i


def _parse_context_skill_lines(lines: list[str], result: dict) -> None:
    in_fence = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            handled, i = _parse_skill_directive(line, i, lines, result)
            if handled:
                i += 1
                continue
        i += 1


def _read_project_context_lines(cwd_path: Path, text: str | None) -> list[str]:
    if text is not None:
        return text.splitlines()
    from agent.prompt_builder import _find_hermes_md
    context_path = _find_hermes_md(cwd_path)
    if not context_path:
        for name in ("AGENTS.md", "agents.md", "CLAUDE.md", "claude.md"):
            candidate = cwd_path / name
            if candidate.exists():
                context_path = candidate
                break
    if not context_path:
        return []
    try:
        return context_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as e:
        logger.debug("Failed to read skill config from %s: %s", context_path, e)
        return []


def _merge_config_project(result: dict) -> None:
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        project_cfg = ((cfg.get("skills") or {}).get("project") or {})
    except Exception:
        logger.debug("Could not load skills.project config", exc_info=True)
        return
    if not isinstance(project_cfg, dict):
        return
    for key in ("include", "exclude", "categories_include", "categories_exclude"):
        val = project_cfg.get(key)
        if isinstance(val, list) and val:
            result.setdefault(key, []).extend(str(v) for v in val)
    fmt = project_cfg.get("index_format")
    if isinstance(fmt, str) and fmt:
        if fmt in _VALID_INDEX_FORMATS:
            result.setdefault("index_format", fmt)
        else:
            logger.warning("Unknown skills.project.index_format '%s' in config.yaml — using 'full'", fmt)


def parse_project_skill_config(cwd: str | None = None, text: str | None = None) -> dict:
    """Extract skills.include / skills.exclude / skills.categories from context files.

    Reads .hermes.md / AGENTS.md / CLAUDE.md (first found wins) and looks for
    skill directives. Falls back to config.yaml ``skills.project`` section.

    If *text* is provided (pre-loaded context file content), skips file I/O.
    Use this when the caller already read the file (e.g. build_context_files_prompt)
    to avoid redundant disk reads.

    Returns dict with optional keys: include, exclude, categories_include,
    categories_exclude, index_format. All values are lists of strings.

    Supported formats in context files:
      skills.include: [skill1, skill2]
      skills.exclude: [cat1, cat2]
      skills.categories.include: [software-development, github]
      skills.categories.exclude: [gaming, smart-home]
      skills.index_format: compact
    """
    cwd_path = Path(cwd).resolve() if cwd else Path.cwd()
    try:
        root = find_project_root(cwd_path) or cwd_path
        trusted = is_project_root_trusted(root)
    except OSError:
        trusted = False
    result: dict = {}
    if trusted:
        lines = _read_project_context_lines(cwd_path, text)
        if lines:
            _parse_context_skill_lines(lines, result)
    _merge_config_project(result)
    return result
