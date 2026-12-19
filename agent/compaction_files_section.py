"""File access metadata for lean compaction handoffs, without file I/O."""

import json
import re
from typing import Any

from tools.builtin.files.v4a import PatchShape, patch_shape


FILES_HEADING = "## Files Read or Edited (newest first; contents not in context)"
_SECTION_RE = re.compile(r"(?ms)^" + re.escape(FILES_HEADING) + r"$.*?(?=^## |\Z)")
_PATCH_HEADER_RE = re.compile(r"^\*\*\*[ \t]*(Update|Add|Delete|Move)[ \t]+File:[ \t]*(.+?)[ \t\r]*$", re.MULTILINE)
_REOPEN = "\nRe-open with read_file before relying on file contents."


def without_files_section(summary: str) -> str:
    """Replace model-written sections only when their heading occupies a whole line."""
    return _SECTION_RE.sub("", summary)


def _extract_accessed_paths(name: str, args: dict[str, Any]) -> list[Any]:
    """Paths touched by a file-tool call; V4A patches are detected via patch_shape."""
    if name != "patch":
        return [args.get("path")]
    shape = patch_shape(args)
    if shape is PatchShape.REPLACE:
        return [args.get("path")]
    if shape is not PatchShape.V4A:
        return []
    accessed: list[Any] = []
    for match in _PATCH_HEADER_RE.finditer(args["patch"]):
        accessed.extend(
            [p.strip() for p in match.group(2).split("->", 1)]
            if match.group(1) == "Move"
            else [match.group(2)]
        )
    return accessed


def build_files_section(turns: list[dict[str, Any]]) -> str:
    """Newest distinct paths from file-tool arguments; edits win over reads."""
    from agent.context_compressor import _redact_compaction_text, _tc_get

    paths: dict[str, str] = {}
    for msg in turns:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            fn = _tc_get(call, "function", {})
            name = _tc_get(fn, "name")
            if name not in {"read_file", "write_file", "patch"}:
                continue
            args = _tc_get(fn, "arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            if not isinstance(args, dict):
                continue
            for path in _extract_accessed_paths(name, args):
                if not isinstance(path, str) or not path.strip():
                    continue
                previous = paths.pop(path, "read")
                paths[path] = "edited" if name != "read_file" else previous
    if not paths:
        return ""
    section = "\n\n" + FILES_HEADING + "\n"
    ordered = list(paths.items())[::-1]
    total = len(ordered)
    shown = 0
    for idx, (path, tag) in enumerate(ordered[:12]):
        path = _redact_compaction_text(path).replace("\r", "\\r").replace("\n", "\\n")
        more_after = total - (idx + 1)
        more_reserve = len(f"(+{more_after} more)\n") if more_after > 0 else 0
        remaining = 1_200 - len(section) - more_reserve - len(_REOPEN) - len(f"- {tag}: \n")
        if remaining < 40:
            break
        limit = min(200, remaining)  # a long path keeps its tail: the file name is what read_file needs
        section += f"- {tag}: {path if len(path) <= limit else '…' + path[-(limit - 1):]}\n"
        shown += 1
    omitted = total - shown
    if omitted > 0:
        section += f"(+{omitted} more)\n"
    return section.rstrip("\n") + _REOPEN
