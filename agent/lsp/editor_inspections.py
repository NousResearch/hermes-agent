"""An editor's own inspection results, shown beside (never mixed into) disk LSP diagnostics.

Hermes' language servers read the saved file; an IDE also inspects the unsaved buffer and runs
inspections no language server has.  ACP has no diagnostics method, but editors expose these results as
read-only tools on their own MCP server.  Two host protocols are understood:

* ``getDiagnostics(uri)`` (IDE MCP servers): ``[{uri, version?, diagnostics: [LSP Diagnostic]}]`` with
  0-based ranges; severity may be a number or ``"Error"``/``"Warning"``/``"Information"``/``"Hint"``.
* ``get_file_problems(filePath, errorsOnly)`` (JetBrains MCP server): problems with ``severity``,
  ``description`` and 1-based ``line``/``column`` (a point, no end).

Only those read tools are ever called, on a server the user named for this request (the consent).  The
editor's results are labelled with their origin and document version and rendered in their own block;
an editor item matching a disk LSP diagnostic (same start + message) is dropped and the LSP line marked
"also reported by the editor".  A host that cannot answer is reported as unavailable, never as clean.
"""
from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.lsp.reporter import SEVERITY_NAMES, _sanitize_field

READ_TOOLS = ("getDiagnostics", "get_file_problems")
MAX_EDITOR_ITEMS = 50
_SEVERITY = {"error": 1, "warning": 2, "warn": 2, "weak_warning": 2, "information": 3, "info": 3, "hint": 4}

_Diags = list[dict[str, Any]]


@dataclass
class EditorInspection:
    server: str
    tool: str = ""
    version: Optional[str] = None  # document version the host reported; None = not reported
    diagnostics: _Diags = field(default_factory=list)
    unavailable: str = ""  # non-empty = the host could not answer, with the reason


def unavailable(server: str, reason: str) -> EditorInspection:
    return EditorInspection(server=server, unavailable=reason)


def tool_arguments(tool: str, abs_path: str, rel_path: str) -> dict[str, Any]:
    """Arguments for ``tool`` asking about one file."""
    if tool == "getDiagnostics":
        from pathlib import Path
        return {"uri": Path(abs_path).as_uri()}
    return {"filePath": rel_path, "errorsOnly": False}


def _severity(value: Any) -> int:
    if isinstance(value, int) and value in SEVERITY_NAMES:
        return value
    return _SEVERITY.get(str(value or "").strip().lower(), 2)


def _point(line: Any, column: Any) -> dict[str, int]:
    return {"line": max(int(line or 1) - 1, 0), "character": max(int(column or 1) - 1, 0)}


def _from_lsp_shape(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    rng = item.get("range")
    if not isinstance(rng, dict) or not isinstance(rng.get("start"), dict):
        return None
    return {"range": {"start": rng["start"], "end": rng.get("end") or rng["start"]},
            "message": str(item.get("message") or ""), "severity": _severity(item.get("severity")),
            "source": item.get("source"), "code": item.get("code")}


def _from_problem(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    if "line" not in item:
        return _from_lsp_shape(item)
    start = _point(item.get("line"), item.get("column"))
    return {"range": {"start": start, "end": start}, "message": str(item.get("description") or item.get("message") or ""),
            "severity": _severity(item.get("severity")), "source": item.get("source") or item.get("inspection")}


def from_host_reply(server: str, tool: str, text: str) -> EditorInspection:
    """Parse a read tool's text reply; an unparseable reply is unavailable, not clean."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return unavailable(server, f"{tool} returned a reply that is not JSON")
    files = data if isinstance(data, list) else [data]
    diags: _Diags = []
    version = None
    for entry in files:
        if not isinstance(entry, dict):
            continue
        if entry.get("version") is not None:
            version = str(entry["version"])
        items = entry.get("diagnostics", entry.get("problems", entry.get("errors")))
        if not isinstance(items, list):
            continue
        parse = _from_lsp_shape if tool == "getDiagnostics" else _from_problem
        diags.extend(d for d in (parse(i) for i in items if isinstance(i, dict)) if d is not None)
    if not isinstance(data, (list, dict)):
        return unavailable(server, f"{tool} returned an unexpected reply shape")
    return EditorInspection(server=server, tool=tool, version=version, diagnostics=diags)


def _key(d: dict[str, Any]) -> tuple:
    """Same finding = same start position + message.  The end is left out: hosts disagree on whether a
    whole-line range ends before or after the line break."""
    s = (d.get("range") or {}).get("start") or {}
    return (s.get("line"), s.get("character"), " ".join(str(d.get("message") or "").split()).lower())


def _line(d: dict[str, Any], suffix: str = "") -> str:
    rng = d.get("range") or {}
    s, e = rng.get("start") or {}, rng.get("end") or rng.get("start") or {}
    where = f"{int(s.get('line', 0)) + 1}:{int(s.get('character', 0)) + 1}"
    if (e.get("line"), e.get("character")) != (s.get("line"), s.get("character")):
        where += f"-{int(e.get('line', 0)) + 1}:{int(e.get('character', 0)) + 1}"
    sev = SEVERITY_NAMES.get(d.get("severity") or 1, "ERROR")
    msg = _sanitize_field(d.get("message"), limit=300)
    code = _sanitize_field(d.get("code"), limit=80)
    source = _sanitize_field(d.get("source"), limit=80)
    return f"{sev} [{where}] {msg}{f' [{code}]' if code else ''}{f' ({source})' if source else ''}{suffix}"


def render(rel_path: str, lsp_diags: Optional[_Diags], editor: Optional[EditorInspection], *, lsp_label: str) -> str:
    """Disk LSP block, then the editor block (or an honest unavailable line), deduplicated.

    ``lsp_diags`` None = no disk verdict (``lsp_label`` says why), never rendered as a clean file."""
    safe = html.escape(rel_path, quote=True)
    editor_keys = {_key(d) for d in editor.diagnostics} if editor and not editor.unavailable else set()
    lsp_keys = {_key(d) for d in lsp_diags or []}
    if lsp_diags is None:
        out = [f"disk diagnostics unavailable: {_sanitize_field(lsp_label, limit=200)}"]
    else:
        lsp_lines = [_line(d, " — also reported by the editor" if _key(d) in editor_keys else "") for d in lsp_diags]
        out = [f'<diagnostics file="{safe}" source="lsp:{html.escape(lsp_label, quote=True)}" text="saved file on disk">',
               *(lsp_lines or ["(none)"]), "</diagnostics>"]
    if editor is None:
        out.append("editor inspections not requested (pass --editor-mcp NAME)")
    elif editor.unavailable:
        out.append(f"editor inspections unavailable ({_sanitize_field(editor.server, limit=80)}): "
                   f"{_sanitize_field(editor.unavailable, limit=300)}")
    else:
        only = [d for d in editor.diagnostics if _key(d) not in lsp_keys]
        version = f' version="{html.escape(editor.version, quote=True)}"' if editor.version else ' version="not reported"'
        origin = html.escape(f"editor:{editor.server}/{editor.tool}", quote=True)
        body = [_line(d) for d in only[:MAX_EDITOR_ITEMS]] or ["(none beyond the disk results)"]
        if len(only) > MAX_EDITOR_ITEMS:
            body.append(f"... and {len(only) - MAX_EDITOR_ITEMS} more")
        out += [f'<editor-inspections file="{safe}" source="{origin}" text="editor buffer"{version}>', *body,
                "</editor-inspections>"]
    return "\n".join(out)


__all__ = ["READ_TOOLS", "EditorInspection", "from_host_reply", "render", "tool_arguments", "unavailable"]
