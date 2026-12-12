"""Token-normalized diff hunks and per-line metadata for ``scripts/lint_diff.py``.

Extracted from ``scripts/ci/lint_baseline.py`` so source-level line matching and move-context
extraction stay separate from baseline cache management and CLI orchestration.
"""

from __future__ import annotations

import io
import json
import keyword
import tokenize
from difflib import SequenceMatcher
from pathlib import Path

from scripts.code_health import gitio

_TRIVIAL_TOKENS = frozenset({
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
    tokenize.ENCODING,
})
_BUILTIN_NAMES = frozenset({
    "int", "str", "float", "bool", "bytes", "list", "dict", "set", "tuple",
    "object", "type", "Any", "None", "True", "False", "Optional", "Union",
    "Callable", "Iterable", "Sequence", "Mapping",
})
_LITERAL_NAMES = frozenset({"None", "True", "False"})
_ASSIGN_OPS = frozenset({":", "=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", "|=", "&=", "^="})


def normalized_code_lines(text: str) -> list[tuple[tuple[int, str], ...]] | list[str]:
    """Per-line code tokens ignoring comments and whitespace (falls back to stripped lines)."""
    raw_lines = text.splitlines()
    per_line: list[list[tuple[int, str]]] = [[] for _ in raw_lines]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in _TRIVIAL_TOKENS:
                continue
            lineno = tok.start[0]
            if 1 <= lineno <= len(per_line):
                per_line[lineno - 1].append((tok.type, tok.string))
    except (tokenize.TokenError, IndentationError):
        return [line.strip() for line in raw_lines]
    return [tuple(items) for items in per_line]


def token_signature(line: tuple[tuple[int, str], ...] | str) -> str:
    if isinstance(line, str):
        return line.strip()
    if not line:
        return ""
    return "\x1f".join(f"{tok_type}:{tok_str}" for tok_type, tok_str in line)


def _line_lhs(line: tuple[tuple[int, str], ...] | str) -> str:
    if isinstance(line, str) or len(line) < 2:
        return ""
    t0, s0 = line[0]
    if t0 != tokenize.NAME or keyword.iskeyword(s0):
        return ""
    if line[1][0] == tokenize.OP and line[1][1] in _ASSIGN_OPS:
        return s0
    if (
        len(line) >= 4
        and line[1] == (tokenize.OP, ".")
        and line[2][0] == tokenize.NAME
        and line[3][0] == tokenize.OP
        and line[3][1] in _ASSIGN_OPS
    ):
        return f"{s0}.{line[2][1]}"
    return ""


def _neighbor_signatures(sigs: list[str]) -> tuple[list[str], list[str]]:
    n = len(sigs)
    prev_sig = [""] * n
    last = ""
    for i in range(n):
        prev_sig[i] = last
        if sigs[i]:
            last = sigs[i]
    next_sig = [""] * n
    nxt = ""
    for i in range(n - 1, -1, -1):
        next_sig[i] = nxt
        if sigs[i]:
            nxt = sigs[i]
    return prev_sig, next_sig


def _hunk_lines(hunks: list[list[int]] | None, side: str) -> set[int]:
    lines: set[int] = set()
    if not hunks:
        return lines
    for b_start, b_count, h_start, h_count in hunks:
        if side == "base" and b_count > 0:
            lines.update(range(b_start, b_start + b_count))
        elif side == "head" and h_count > 0:
            lines.update(range(h_start, h_start + h_count))
    return lines


def _line_meta_entries(
    lines: list[tuple[tuple[int, str], ...]] | list[str],
    *,
    hunks: list[list[int]] | None,
    side: str,
    whole_file_moved: bool,
) -> list[dict[str, object]]:
    sigs = [token_signature(ln) for ln in lines]
    prev_sig, next_sig = _neighbor_signatures(sigs)
    moved_lines = set() if whole_file_moved else _hunk_lines(hunks, side)

    entries: list[dict[str, object]] = []
    for idx, ln in enumerate(lines):
        sig = sigs[idx]
        if not sig:
            entries.append({})
            continue
        if isinstance(ln, str):
            names: list[str] = []
            lits: list[str] = []
            lhs = ""
        else:
            lhs = _line_lhs(ln)
            names = sorted({
                s for t, s in ln
                if t == tokenize.NAME and not keyword.iskeyword(s) and s not in _BUILTIN_NAMES
            })
            lits = sorted({
                s for t, s in ln
                if t in (tokenize.STRING, tokenize.NUMBER)
                or (t == tokenize.NAME and s in _LITERAL_NAMES)
            })
        entries.append({
            "sig": sig,
            "prev": prev_sig[idx],
            "next": next_sig[idx],
            "lhs": lhs,
            "names": names,
            "lits": lits,
            "moved": whole_file_moved or ((idx + 1) in moved_lines),
        })
    return entries


def diff_hunks_from_lines(
    base_lines: list[tuple[tuple[int, str], ...]] | list[str],
    head_lines: list[tuple[tuple[int, str], ...]] | list[str],
) -> list[list[int]]:
    if base_lines == head_lines:
        return []
    hunks: list[list[int]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, base_lines, head_lines, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            hunks.append([i1, 0, j1 + 1, j2 - j1])
        elif tag == "delete":
            hunks.append([i1 + 1, i2 - i1, j1, 0])
        else:
            hunks.append([i1 + 1, i2 - i1, j1 + 1, j2 - j1])
    return hunks


def diff_hunks(base_text: str, head_text: str) -> list[list[int]]:
    """Return compact ``-U0`` diff hunks ``[base_start, base_count, head_start, head_count]``."""
    return diff_hunks_from_lines(normalized_code_lines(base_text), normalized_code_lines(head_text))


def build_diff_context(
    repo: Path,
    base_sha: str,
    head_rev: str | None,
    changes: list[gitio.Change],
    renames: dict[str, str],
) -> tuple[dict[str, list[list[int]]], dict[str, list[dict[str, object]]], dict[str, list[dict[str, object]]]]:
    """Build per-file diff hunks and normalized line metadata across all Python files in ``changes``."""
    line_map: dict[str, list[list[int]]] = {}
    base_sigs: dict[str, list[dict[str, object]]] = {}
    head_sigs: dict[str, list[dict[str, object]]] = {}
    for c in changes:
        old_lines = None
        head_lines = None
        hunks: list[list[int]] | None = None
        if c.status in ("M", "R", "D") and c.old and c.old.endswith((".py", ".pyi")):
            old_text = gitio.read_file(repo, base_sha, c.old)
            if old_text is not None:
                old_lines = normalized_code_lines(old_text)
        if c.status in ("M", "R", "A") and c.new and c.new.endswith((".py", ".pyi")):
            new_text = gitio.read_file(repo, head_rev, c.new)
            if new_text is not None:
                head_lines = normalized_code_lines(new_text)
        if c.status in ("M", "R") and c.new and old_lines is not None and head_lines is not None:
            hunks = diff_hunks_from_lines(old_lines, head_lines)
            line_map[c.new] = hunks
        if old_lines is not None and c.old:
            base_sigs[renames.get(c.old, c.old)] = _line_meta_entries(
                old_lines, hunks=hunks, side="base", whole_file_moved=(c.status == "D")
            )
        if head_lines is not None and c.new:
            head_sigs[c.new] = _line_meta_entries(
                head_lines, hunks=hunks, side="head", whole_file_moved=(c.status == "A")
            )
    return line_map, base_sigs, head_sigs


def referenced_lines(ruff_raw: str, ty_raw: str, renames: dict[str, str] | None = None) -> dict[str, set[int]]:
    refs: dict[str, set[int]] = {}
    for raw, kind in ((ruff_raw, "ruff"), (ty_raw, "ty")):
        if not raw or raw == "[]":
            continue
        try:
            entries = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if kind == "ruff":
                path = str(entry.get("filename") or "").replace("\\", "/")
                lineno = int((entry.get("location") or {}).get("row") or 0)
            else:
                loc = entry.get("location") or {}
                path = str(loc.get("path") or "").replace("\\", "/")
                lineno = int(((loc.get("positions") or {}).get("begin") or {}).get("line") or 0)
            if not path or lineno <= 0:
                continue
            if renames and path in renames:
                path = renames[path]
            refs.setdefault(path, set()).add(lineno)
    return refs


def slice_line_tokens(
    sigs: dict[str, list[dict[str, object]]], refs: dict[str, set[int]]
) -> dict[str, dict[str, dict[str, object]]]:
    out: dict[str, dict[str, dict[str, object]]] = {}
    for path, lines in refs.items():
        file_sigs = sigs.get(path)
        if not file_sigs:
            continue
        selected = {
            str(ln): file_sigs[ln - 1]
            for ln in sorted(lines)
            if 1 <= ln <= len(file_sigs) and file_sigs[ln - 1]
        }
        if selected:
            out[path] = selected
    return out
