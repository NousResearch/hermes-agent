"""security-guidance plugin — fast pattern-matched security warnings on file writes.

Scans content written by ``write_file`` / ``patch`` / ``skill_manage`` for known dangerous patterns
and appends a ``⚠️ Security guidance`` block to the tool result; the file is still written and the
model self-corrects next turn. Warn (not block) by default because patterns have a real false-positive
rate (``eval(`` in a tokenizer, ECB in a test fixture); ``SECURITY_GUIDANCE_BLOCK=1`` refuses the write
instead, ``SECURITY_GUIDANCE_DISABLE=1`` is a kill switch. Pattern data: ``patterns.py`` (Apache-2.0 fork).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from . import patterns as _patterns

logger = logging.getLogger(__name__)

# tool name -> (path_arg_name, content_arg_names). Every populated content field is scanned
# (patch's new_string vs raw patch text; skill_manage's file_path is the path inside the skill dir).
_TARGET_TOOLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "write_file": ("path", ("content",)),
    "patch": ("path", ("new_string", "patch")),
    "skill_manage": ("file_path", ("file_content", "new_string")),
}

# Characters one regex search sees: some patterns backtrack along a whole line, so an unbounded search
# of a multi-MB single-line file would stall the agent loop. Neighbouring windows share the overlap.
_SCAN_WINDOW = 256 * 1024
_SCAN_OVERLAP = 4 * 1024

_TRUTHY = {"1", "true", "yes", "on"}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in _TRUTHY


def _compile_rules() -> list[dict[str, Any]]:
    """Pre-compile regexes once; substrings stay plain (``in`` beats a literal regex)."""
    compiled: list[dict[str, Any]] = []
    for rule in _patterns.SECURITY_PATTERNS:
        try:
            regex = re.compile(rule["regex"]) if rule.get("regex") else None
        except re.error as err:
            logger.warning("security-guidance: skipping rule %s — invalid regex %r: %s", rule["ruleName"], rule["regex"], err)
            continue
        compiled.append({
            "ruleName": rule["ruleName"], "reminder": rule["reminder"], "path_filter": rule.get("path_filter"),
            "path_check": rule.get("path_check"), "substrings": tuple(rule.get("substrings", ())), "regex": regex,
        })
    return compiled


_COMPILED: list[dict[str, Any]] = _compile_rules()


def _rule_matches(entry: dict[str, Any], path: str, content: str) -> bool:
    """One rule against one write; a raising path predicate is a non-match. path_check rules fire on
    the path ALONE and never scan content; path_filter gates content rules to relevant file types."""
    try:
        if entry["path_check"] is not None:
            return bool(entry["path_check"](path))
        if entry["path_filter"] is not None and not entry["path_filter"](path):
            return False
    except Exception:
        return False
    return any(sub in content for sub in entry["substrings"]) or (entry["regex"] is not None and _regex_hits(entry["regex"], content))


def _regex_hits(regex: re.Pattern[str], content: str) -> bool:
    """Whether *regex* matches anywhere, searched window by window. ``pos`` keeps the text before a window
    visible to lookbehinds, and a match that starts in the overlap is left to the next window: this one
    may have cut off the text a lookahead has to see (``yaml.load(f, Loader=SafeLoader)``)."""
    step = _SCAN_WINDOW - _SCAN_OVERLAP
    for start in range(0, len(content), step):
        match = regex.search(content, start, start + _SCAN_WINDOW)
        if match is not None and match.start() < start + step:
            return True
    return False


def _scan_content(path: str, content: str) -> list[tuple[str, str]]:
    """Return [(ruleName, reminder), ...]; each rule fires at most once per call."""
    if not content:
        return []
    path = path or ""
    return [(e["ruleName"], e["reminder"]) for e in _COMPILED if _rule_matches(e, path, content)]


def _iter_scan_contents(tool_name: str, args: dict[str, Any], content_keys: tuple[str, ...]) -> tuple[list[str], bool]:
    """Return ``(non_empty_contents, has_write_payload)`` for *tool_name*."""
    contents = [val for ck in content_keys if isinstance(val := args.get(ck), str) and val]
    has_payload = any(isinstance(args.get(ck), str) for ck in content_keys)
    edits = args.get("edits") if tool_name == "patch" else None
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict) and isinstance(ns := item.get("new_string"), str):
                # A deletion has an old string. An empty schema placeholder does not.
                if not ns and not item.get("old_string"):
                    continue
                has_payload = True
                if ns:
                    contents.append(ns)
    return contents, has_payload


def _scan_args(tool_name: str, args: Any) -> list[tuple[str, str]]:
    """Shared scan for both hooks (block mode via pre_tool_call, warn mode via transform)."""
    spec = _TARGET_TOOLS.get(tool_name)
    if _env_flag("SECURITY_GUIDANCE_DISABLE") or spec is None or not isinstance(args, dict):
        return []
    path_key, content_keys = spec
    path = raw_path if isinstance(raw_path := args.get(path_key), str) else ""
    contents, has_payload = _iter_scan_contents(tool_name, args, content_keys)
    if not has_payload:
        return []
    seen: set[str] = set()
    findings: list[tuple[str, str]] = []
    # Path-only rules fire whenever any valid write payload is present (including deletion-only batches).
    for entry in _COMPILED:
        if entry["path_check"] is not None and _rule_matches(entry, path, ""):
            seen.add(entry["ruleName"])
            findings.append((entry["ruleName"], entry["reminder"]))
    for val in contents:
        for rule_name, reminder in _scan_content(path, val):
            if rule_name not in seen:
                seen.add(rule_name)
                findings.append((rule_name, reminder))
    return findings


def _format_warning_block(findings: list[tuple[str, str]]) -> str:
    """Render findings into the Markdown block appended to the tool result."""
    names = ", ".join(name for name, _ in findings)
    lines = ["", "---", f"⚠️ Security guidance — {len(findings)} pattern{'s' if len(findings) != 1 else ''} matched ({names})", ""]
    for _, reminder in findings:
        lines += [reminder, ""]
    lines.append(
        "Pattern matches can be false positives. If the construct is safe in this "
        "context, briefly document why in a code comment and continue. Otherwise, "
        "fix the code before moving on."
    )
    return "\n".join(lines)


def _on_pre_tool_call(tool_name: str = "", args: Any = None, **_: Any) -> Optional[dict[str, str]]:
    """Block mode only: refuse the write if any pattern matches (None = let it through)."""
    findings = _scan_args(tool_name, args) if _env_flag("SECURITY_GUIDANCE_BLOCK") else []
    if not findings:
        return None
    return {
        "action": "block",
        "message": "security-guidance refused this write: " + _format_warning_block(findings) + "\n\nTo override, unset SECURITY_GUIDANCE_BLOCK and retry.",
    }


def _on_transform_tool_result(tool_name: str = "", args: Any = None, result: Any = None, **_: Any) -> Optional[str]:
    """Warn mode: append the warning block to the result string (None = unchanged)."""
    # In block mode pre_tool_call already handled it — the tool didn't run, no result to wrap.
    findings = [] if _env_flag("SECURITY_GUIDANCE_BLOCK") or not isinstance(result, str) else _scan_args(tool_name, args)
    if not findings:
        return None
    # Don't decorate error results — the model already has bigger problems.
    try:
        parsed = json.loads(result)
        if isinstance(parsed, dict) and "error" in parsed and len(parsed) <= 2:
            return None
    except (ValueError, TypeError):
        pass
    return result + "\n\n" + _format_warning_block(findings)


def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("transform_tool_result", _on_transform_tool_result)
