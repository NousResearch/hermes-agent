"""Deterministic, format-aware summaries for oversized tool-result previews."""

from __future__ import annotations

import json
import re
from typing import Any

from tools.budget_config import BudgetConfig
from tools.results import maybe_persist_tool_result

_MAX_SUMMARY_CHARS = 400
_PYTEST_HEADER = "short test summary info"
_PYTEST_OUTCOME_RE = re.compile(
    r"\b\d+\s+(?:passed|failed|error|errors|skipped|xfailed|xpassed)\b",
    re.IGNORECASE,
)
_GIT_FIELD_RE = re.compile(r"^(?:commit |tree |author |Author:|AuthorDate:|CommitDate:|Date:)")
_SEARCH_KEYS = frozenset({"matches", "files", "counts", "matches_text", "matches_format"})


def _bounded(parts: list[str], separator: str = "\n") -> str | None:
    selected: list[str] = []
    length = 0
    for part in parts:
        part = part.strip("\r")
        if not part:
            continue
        added = len(part) + (len(separator) if selected else 0)
        if length + added > _MAX_SUMMARY_CHARS:
            if not selected:
                return part[:_MAX_SUMMARY_CHARS]
            break
        selected.append(part)
        length += added
    return separator.join(selected) or None


def _bounded_with_tail(parts: list[str], tail: str | None) -> str | None:
    if not tail:
        return _bounded(parts)
    tail = tail[:_MAX_SUMMARY_CHARS]
    selected: list[str] = []
    used = len(tail)
    for part in parts:
        if not part or part == tail:
            continue
        added = len(part) + 1
        if used + added > _MAX_SUMMARY_CHARS:
            break
        selected.append(part)
        used += added
    selected.append(tail)
    return "\n".join(selected)


def _summarize_pytest(content: str) -> str | None:
    lines = content.splitlines()
    headers = [index for index, line in enumerate(lines) if _PYTEST_HEADER in line]
    if not headers:
        return None
    block = lines[headers[-1] + 1:]
    outcomes = [line for line in block if line.startswith(("FAILED ", "ERROR "))]
    counters = [line for line in block if _PYTEST_OUTCOME_RE.search(line)]
    return _bounded_with_tail(outcomes, counters[-1] if counters else None)


def _summarize_git(content: str) -> str | None:
    lines = content.splitlines()
    fields = [line for line in lines if _GIT_FIELD_RE.match(line)]
    if not fields or not fields[0].startswith("commit "):
        return None
    return _bounded(fields)


def _search_paths(payload: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    matches = payload.get("matches")
    if isinstance(matches, list):
        paths.extend(
            match["path"] for match in matches
            if isinstance(match, dict) and isinstance(match.get("path"), str)
        )
    files = payload.get("files")
    if isinstance(files, list):
        paths.extend(path for path in files if isinstance(path, str))
    counts = payload.get("counts")
    if isinstance(counts, dict):
        paths.extend(path for path in counts if isinstance(path, str))
    matches_text = payload.get("matches_text")
    if isinstance(matches_text, str):
        paths.extend(line for line in matches_text.splitlines() if line and not line[0].isspace())
    return list(dict.fromkeys(paths))


def _summarize_search(payload: dict[str, Any]) -> str | None:
    total = payload.get("total_count")
    if not isinstance(total, int) or isinstance(total, bool) or not (_SEARCH_KEYS & payload.keys()):
        return None
    parts = [f"matches: {total}"]
    paths = _search_paths(payload)
    if paths:
        parts.append(f"paths: {', '.join(paths[:3])}")
    return _bounded(parts, "; ")


def _summarize_json(payload: dict[str, Any], raw: str) -> str:
    if not payload:
        return raw.strip()
    parts = [f"keys: {', '.join(str(key) for key in payload)}"]
    arrays = [f"{key}={len(value)}" for key, value in payload.items() if isinstance(value, list)]
    if arrays:
        parts.append(f"arrays: {', '.join(arrays)}")
    return _bounded(parts, "; ") or raw.strip()[:_MAX_SUMMARY_CHARS]


def summarize(tool_name: str, content: str, args: dict | None = None) -> str | None:
    """Return a factual summary for a recognized output shape, otherwise ``None``."""
    del tool_name, args
    if not isinstance(content, str) or not content:
        return None

    summary = _summarize_pytest(content) or _summarize_git(content)
    if summary is not None:
        return summary

    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    return _summarize_search(payload) or _summarize_json(payload, content)


def persist_with_summary(
    content: str,
    tool_name: str,
    tool_use_id: str,
    args: dict,
    env,
    config: BudgetConfig,
) -> str:
    """Persist ``content`` and prepend a recognized summary to the retained preview."""
    persisted = maybe_persist_tool_result(
        content=content,
        tool_name=tool_name,
        tool_use_id=tool_use_id,
        env=env,
        config=config,
    )
    if persisted == content:
        return persisted
    summary = summarize(tool_name, content, args)
    if summary is None:
        return persisted

    preview_label = "Preview (first "
    label_start = persisted.find(preview_label)
    if label_start >= 0:
        preview_start = persisted.find("\n", label_start)
        if preview_start >= 0:
            preview_start += 1
            return f"{persisted[:preview_start]}{summary}\n\n{persisted[preview_start:]}"
    return f"{summary}\n\n{persisted}"
