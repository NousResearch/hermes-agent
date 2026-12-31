"""Project-scoped skill filtering, dense index formats and the skills prompt snapshot.

Split out of ``agent/prompt_builder.py`` to keep that module under its size ratchet.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from functools import lru_cache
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
from approval.threat_patterns import scan_for_threats as _scan_for_threats
from utils.text import strip_tool_metadata_text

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


def _fallback_path(entry: dict, roots: list[tuple[int, Path]]) -> Optional[str]:
    """The path that lists *entry* when its name cannot be shown, or None when the path reads back as
    another name (agent.skills_index_delta) or skill_view would load something else by it."""
    path = entry["path_name"]
    # skill_view reads any ":" as plugin:skill, before it looks at the disk.
    if not path or "," in path or ":" in path or path != path.strip():
        return None
    # The catalog has neither flat <path>.md files nor quarantined project skills, and both can win the path.
    from tools.skills_tool import locate_skill  # health: allow PLC0415 -- skills_tool registers tools at import; needed only for a flagged name
    _error, _skill_dir, found = locate_skill(path, None, roots)
    return path if found is not None and found.resolve() == entry["path"].resolve() else None


def _label_visible_entries(visible_entries: list[dict], skills_by_category: dict[str, list[tuple[str, str]]],
                           roots: list[tuple[int, Path]]) -> bool:
    """Index rows under each entry's ``load_name`` (what skill_view accepts), with org labeling +
    FAIL-LOUD org/personal collisions (neither silently wins). True when a row depended on flat
    ``<name>.md`` files, which the prompt cache key does not track."""
    from agent.skill_utils import TIER_PROJECT
    used_fallback = False
    name_owners: dict[str, set[str]] = {}
    for entry in visible_entries:
        name_owners.setdefault(_entry_name(entry), set()).add("org" if entry.get("org_id") else "personal")
    for entry in (e for e in visible_entries if e["load_name"]):
        desc = entry.get("description", "")
        if entry.get("tier") == TIER_PROJECT:
            desc = f"[project] {desc}".strip()
        org_id = entry.get("org_id")
        if org_id:
            author = entry.get("org_author") or ""
            desc = f"[org-shared{': by ' + author if author else ''}] {desc}".strip()
        fm = _entry_name(entry)
        if "org" in name_owners.get(fm, ()) and len(name_owners[fm]) > 1:
            desc = f"[name collision — also exists {'personally' if org_id else 'in your org'}; load via category path] {desc}".strip()
        category = _index_label(f"org:{org_id}" if org_id else entry.get("category")) or "general"
        if category.lstrip().startswith("- ") or "[names only]:" in category:  # its header would read as skill rows
            category = "general"
        name = _index_label(entry["load_name"])
        if name is None:
            used_fallback = True
            name = _index_label(_fallback_path(entry, roots))
        if name:
            skills_by_category.setdefault(category, []).append((name, desc))
    return used_fallback


# Everything str.splitlines() ends a line on. An index row is one physical line (the turn-delta
# parser reads rows by line), so a description's line breaks render as spaces; tabs/NBSP stay.
_ROW_BREAK_RE = re.compile("[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]+")
# Characters that render as nothing: Unicode's Default_Ignorable set without the TAG block, plus the control and
# annotation characters a quoted YAML string can hold.
_HIDDEN = ("\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f"
           "\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufffb\U0001bca0-\U0001bca3"
           "\U0001d173-\U0001d17a\U000e0080-\U000e0fff")
_HIDDEN_RE = re.compile(f"[{_HIDDEN}]+")
_HIDDEN_OR_TAG_RE = re.compile(f"[{_HIDDEN}\U000e0000-\U000e007f]+")
_HIDDEN_IN_WORD_RE = re.compile(rf"(?<=[A-Za-z0-9_])[{_HIDDEN}\U000e0000-\U000e007f]+(?=[A-Za-z0-9_])")
_HIDDEN_BY_WORD_RE = re.compile(
    rf"(?<=[A-Za-z0-9_])[{_HIDDEN}\U000e0000-\U000e007f]+|[{_HIDDEN}\U000e0000-\U000e007f]+(?=[A-Za-z0-9_])")
# NFKC turns these emoji into letters, which would put their variation selector inside a word.
_LETTER_EMOJI_RE = re.compile("(?<=[\u2122\u2139\u24c2])\ufe0f")


def _index_field(text: str) -> tuple[str, list[str]]:
    """``(text as one row shows it, findings)`` for text a SKILL.md puts into the index.

    Hidden TAG and bidi characters are dropped. Other hidden characters stay (emoji and several scripts
    need them), so the scan reads the text with them removed and with them as spaces. Several beside
    words can mix both uses, which neither reading shows, so then one inside an ASCII word is a finding.
    Scope "all", not the context files' "context": that one also matches plain topic words
    ("metasploit", "pretend to be"), which a skill description may use."""
    row = _ROW_BREAK_RE.sub(" ", text)
    shown = strip_tool_metadata_text(row)
    raw = unicodedata.normalize("NFKC", _LETTER_EMOJI_RE.sub("", row))
    joined = _HIDDEN_RE.sub("", unicodedata.normalize("NFKC", shown))
    findings = _scan_for_threats(joined, scope="all")
    if (spaced := _HIDDEN_OR_TAG_RE.sub(" ", raw)) != joined:
        findings += [f for f in _scan_for_threats(spaced, scope="all") if f not in findings]
    if _HIDDEN_IN_WORD_RE.search(raw) and len(_HIDDEN_BY_WORD_RE.findall(raw)) > 1:
        findings.append("hidden_characters_in_words")
    if any(tag in view.lower() for view in (joined, spaced) for tag in ("</available_skills", "</available skills")):
        findings.append("index_end_tag")
    return shown, findings


# Cached: an index with app-gated rows is rendered again every turn, and one warning per text is enough.
@lru_cache(maxsize=4096)
def _index_description(desc: str) -> str:
    """*desc* for its index row; one that carries instructions is replaced, the skill stays listed."""
    shown, findings = _index_field(desc)
    if not findings:
        return shown if _HIDDEN_RE.sub("", shown).strip() else ""  # "- name: " would read back as the name "name:"
    logger.warning("Skill description left out of the skills index (%s): %r", ", ".join(findings), desc)
    return "[BLOCKED: description contained potential prompt injection]"


@lru_cache(maxsize=4096)
def _index_label(name: Optional[str]) -> Optional[str]:
    """*name* if the index can show it unchanged (skill_view needs the exact text), else None."""
    if not name:
        return None
    if _index_field(name) == (name, []):
        return name
    logger.warning("Skill or category name cannot be shown in the skills index: %r", name)
    return None


def _render_skills_index(
    skills_by_category: dict[str, list[tuple[str, str]]],
    compact_categories: frozenset[str] | None, available_tools: set[str] | None, unloadable: list[str] = (),
) -> str:
    """Render the ## Skills block; "" when there is nothing to list. *unloadable* names (different skills
    sharing a name AND relative path within one tier — one root or several) get a rename note instead of a row skill_view would refuse."""
    if not skills_by_category:
        return ""
    # Demoted categories collapse to one names-only line. NEVER drop entries — agent-created skills are the
    # model's project memory and it won't rediscover them via skills_list. Nested categories follow their parent.
    demoted = frozenset(cat for cat in skills_by_category if cat.split("/", 1)[0] in (compact_categories or frozenset()))
    hidden_note = (
        "\n(Categories marked [names only] are outside the current coding "
        "context, so their descriptions are omitted — the skills work "
        "normally and load with skill_view(name) as usual.)"
    ) if demoted else ""
    if unloadable:
        hidden_note += (f"\n(A copy of {', '.join(unloadable)} is not listed: it shares both its name and its path "
                        "with a different skill in the same skills directory tier (e.g. another external_dirs entry), "
                        "so skill_view cannot load it — rename one.)")
    # Don't name web_search when the session has no web tools (dangling reference).
    _basic_tools = "terminal" if available_tools is not None and "web_search" not in available_tools else "web_search or terminal"
    index_lines = []
    for category in sorted(skills_by_category):
        entries = skills_by_category[category]
        if category in demoted:
            index_lines.append(f"  {category} [names only]: {', '.join(sorted({n for n, _ in entries}))}")
            continue
        rows: dict[str, str] = {}
        for name, desc in sorted(entries, key=lambda x: x[0]):  # stable: first entry per name wins
            rows.setdefault(name, _index_description(desc))
        # A one-skill category is a single top-level row: its header would only repeat what the row
        # says (a skill at the top of the tree is its own category, so the name printed twice).
        indent = "  " if len(rows) == 1 else "    "
        if len(rows) > 1:
            index_lines.append(f"  {category}:")
        index_lines.extend(f"{indent}- {name}: {desc}" if desc else f"{indent}- {name}" for name, desc in rows.items())
    from agent.oneshot_footprint import ONESHOT_SKILLS_LOAD_GUIDANCE, is_single_query_session
    if is_single_query_session():
        return (
            ONESHOT_SKILLS_LOAD_GUIDANCE
            + "\n<available_skills>\n" + "\n".join(index_lines) + "\n</available_skills>"
            + hidden_note
        )
    return (
        "## Skills\n"
        "Before replying, scan the skills below. If a skill matches or is even partially relevant to your "
        "task, you MUST load it with skill_view(name) and follow its instructions. Err on the side of "
        "loading — it is always better to have context you don't need than to miss critical steps, pitfalls, "
        "or established workflows. Skills contain specialized knowledge — API endpoints, tool-specific "
        "commands, and proven workflows that outperform general-purpose approaches. Load the skill "
        f"even if you think you could handle the task with basic tools like {_basic_tools}. "
        "Skills also encode the user's preferred approach, conventions, and quality standards for tasks like "
        "code review, planning, and testing — load them even for tasks you already know how to do, because "
        "the skill defines how it should be done here.\n"
        "If a skill has issues, fix it with skill_manage(action='patch').\n"
        "After difficult/iterative tasks, offer to save as a skill. If a skill you loaded was missing steps, "
        "had wrong commands, or needed pitfalls you discovered, update it before finishing.\n"
        "\n"
        "<available_skills>\n"
        + "\n".join(index_lines) + "\n"
        "</available_skills>\n\n"
        "Only proceed without loading a skill if genuinely none are relevant to the task."
        + hidden_note
    )


def _entry_name(entry: dict) -> str:
    return entry.get("frontmatter_name") or entry.get("skill_name") or ""
