"""Structure-aware TOC extraction and isolated subagent digestion guidance for massive payloads.

Works exclusively with Hermes's existing ``read_file`` and ``delegate_task`` tools — zero new
core tools. Defaults to ``mode="suggest"`` so normal tool spills (<200K chars) are untouched
and no unexpected subagent tokens are spent automatically.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

try:
    from agent.delegation_context import (
        is_delegated_child_process_context as _is_delegated_child,
    )
except ImportError:
    from agent.delegation_context import is_delegated_child_context as _is_delegated_child
from agent.model_metadata import CHARS_PER_TOKEN

DigestMode = Literal["off", "suggest"]

DEFAULT_DIGEST_THRESHOLD_CHARS: int = 200_000
DEFAULT_DIGEST_CHUNK_CHARS: int = 80_000
DEFAULT_DIGEST_MAX_CHUNKS: int = 12
DEFAULT_DIGEST_MAX_TURNS: int = 6
DEFAULT_DIGEST_MAX_DEPTH: int = 1
MAX_READ_FILE_LINE_CHARS: int = 2_000  # matches tools.results.DEFAULT_MAX_LINE_LENGTH

_WINDOW_DIGEST_FRACTION: float = 0.40
_WINDOW_INLINE_FRACTION: float = 0.15
_DEFAULT_INLINE_CHARS: int = 100_000
_MIN_INLINE_CHARS: int = 8_000
_MIN_TIGHT_ROOM_DIGEST_CHARS: int = 32_000

_MAX_OUTLINE_SCAN_CHARS: int = 1_048_576  # 1 MiB fast scan bound
_MAX_JSON_PARSE_CHARS: int = 1_048_576

_MD_EXTENSIONS = frozenset({".md", ".markdown", ".mdx"})
_JSON_EXTENSIONS = frozenset({".json", ".jsonl", ".ndjson"})
_CODE_EXTENSIONS = frozenset({
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".kt", ".rb", ".sh", ".bash",
})

_MAX_HEADING_LINE_CHARS: int = 256
_MD_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.+)$")
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CODE_DEF_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:"
    r"(?:async\s+)?def\s+(?P<py_fn>[A-Za-z_]\w*)"
    r"|class\s+(?P<cls>[A-Za-z_]\w*)"
    r"|(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(?P<js_fn>[A-Za-z_$][\w$]*)"
    r"|export\s+(?:default\s+)?(?:class|const|let|var|interface|type|enum)\s+(?P<exp>[A-Za-z_$][\w$]*)"
    r"|func\s+(?:\([^)]*\)\s*)?(?P<go_fn>[A-Za-z_]\w*)"
    r"|(?:pub\s+)?(?:async\s+)?fn\s+(?P<rs_fn>[A-Za-z_]\w*)"
    r")\b"
)
_JSON_TOP_KEY_RE = re.compile(r'^\s{0,4}"([^"\\]{1,80})"\s*:\s*(.*)$')
_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_LOG_ERROR_RE = re.compile(r"\b(?:ERROR|CRITICAL|FATAL|Traceback|Exception)\b")
_LOG_WARN_RE = re.compile(r"\b(?:WARN|WARNING)\b")


class PayloadClassification(StrEnum):
    """Intake tier for a tool or document payload."""

    INLINE = "inline"
    SPILL_AND_PAGE = "spill_and_page"
    DIGEST_RECOMMENDED = "digest_recommended"


@dataclass(frozen=True)
class DigestPolicy:
    """Configuration for massive-payload digestion guidance.

    ``mode`` is ``"off"`` (disable digestion guidance) or ``"suggest"`` (default; emit
    structure outline plus paged-read / isolated-subagent guidance). Legacy ``"auto"``
    config values normalize to ``"suggest"`` so no background subagent tokens are spent
    implicitly.
    """

    mode: DigestMode = "suggest"
    threshold_chars: int = DEFAULT_DIGEST_THRESHOLD_CHARS
    chunk_chars: int = DEFAULT_DIGEST_CHUNK_CHARS
    max_chunks: int = DEFAULT_DIGEST_MAX_CHUNKS
    max_turns: int = DEFAULT_DIGEST_MAX_TURNS
    max_depth: int = DEFAULT_DIGEST_MAX_DEPTH


@dataclass(frozen=True)
class DigestChunk:
    """One 1-based line-aligned chunk planned for sequential or delegated reading."""

    index: int
    start_line: int
    end_line: int
    char_count: int
    covered_chunks: int
    total_chunks: int
    max_line_chars: int = 0


def _positive_int(raw: Any, default: int) -> int:
    try:
        if isinstance(raw, bool):
            return default
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if value > 0 else default


def _non_negative_int(raw: Any, default: int) -> int:
    try:
        if isinstance(raw, bool):
            return default
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if value >= 0 else default


def load_digest_policy() -> DigestPolicy:
    """Read optional ``payload_digest:`` config via ``load_config_readonly``; fail-open.

    ``mode`` accepts ``"off"`` (or YAML boolean ``false``) and ``"suggest"`` (default).
    Legacy ``"auto"`` values normalize to ``"suggest"``.
    """
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        block = cfg.get("payload_digest") if isinstance(cfg, dict) else None
    except Exception:  # health: allow BLE001 -- fail-open config read
        block = None
    if not isinstance(block, dict):
        return DigestPolicy()

    raw_val = block.get("mode", "suggest")
    if raw_val is False:
        mode: DigestMode = "off"
    else:
        raw_mode = str(raw_val).strip().lower()
        mode = "off" if raw_mode == "off" else "suggest"
    return DigestPolicy(
        mode=mode,
        threshold_chars=_positive_int(block.get("threshold_chars"), DEFAULT_DIGEST_THRESHOLD_CHARS),
        chunk_chars=_positive_int(block.get("chunk_chars"), DEFAULT_DIGEST_CHUNK_CHARS),
        max_chunks=_positive_int(block.get("max_chunks"), DEFAULT_DIGEST_MAX_CHUNKS),
        max_turns=_positive_int(block.get("max_turns"), DEFAULT_DIGEST_MAX_TURNS),
        max_depth=_non_negative_int(block.get("max_depth"), DEFAULT_DIGEST_MAX_DEPTH),
    )


def extract_agent_context_usage(agent: Any) -> tuple[int | None, int | None]:
    """Read ``(context_length, used_tokens)`` from an agent's context compressor; fail-open."""
    if agent is None:
        return None, None
    cc = getattr(agent, "context_compressor", None)
    if cc is None:
        return None, None
    raw_ctx = getattr(cc, "context_length", None)
    ctx = raw_ctx if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0 else None
    raw_used = getattr(cc, "last_prompt_tokens", None)
    used = raw_used if isinstance(raw_used, int) and not isinstance(raw_used, bool) and raw_used > 0 else None
    return ctx, used


def effective_threshold_chars(
    context_length: int | None = None,
    policy: DigestPolicy | None = None,
) -> int:
    """Return the digest threshold in characters, scaled down for smaller context windows."""
    pol = policy or load_digest_policy()
    if context_length is not None and context_length > 0:
        scaled = int(context_length * CHARS_PER_TOKEN * _WINDOW_DIGEST_FRACTION)
        return max(1, min(pol.threshold_chars, scaled))
    return pol.threshold_chars


def _inline_threshold_chars(context_length: int | None, used_tokens: int | None) -> int:
    if context_length is None or context_length <= 0:
        return _DEFAULT_INLINE_CHARS
    window_chars = context_length * CHARS_PER_TOKEN
    inline_cap = max(
        _MIN_INLINE_CHARS,
        min(int(window_chars * _WINDOW_INLINE_FRACTION), _DEFAULT_INLINE_CHARS),
    )
    if used_tokens is not None and used_tokens >= 0:
        remaining_chars = max(0, (context_length - used_tokens) * CHARS_PER_TOKEN)
        inline_cap = min(inline_cap, max(1_500, int(remaining_chars * 0.35)))
    return inline_cap


def classify_payload(
    size_chars: int,
    *,
    context_length: int | None = None,
    used_tokens: int | None = None,
    is_subagent: bool = False,
    policy: DigestPolicy | None = None,
) -> PayloadClassification:
    """Classify a payload into ``inline``, ``spill_and_page``, or ``digest_recommended``.

    Caps at ``spill_and_page`` whenever ``policy.mode == "off"``, ``policy.max_depth <= 0``,
    or execution is already inside a delegated subagent to guarantee zero recursion.
    """
    if size_chars <= 0:
        return PayloadClassification.INLINE

    pol = policy or load_digest_policy()
    inline_cap = _inline_threshold_chars(context_length, used_tokens)
    digest_threshold = effective_threshold_chars(context_length, pol)

    if used_tokens is not None and context_length is not None and context_length > 0:
        remaining_chars = max(0, (context_length - used_tokens) * CHARS_PER_TOKEN)
        if remaining_chars > 0:
            tight_threshold = max(_MIN_TIGHT_ROOM_DIGEST_CHARS, int(remaining_chars * 0.60))
            digest_threshold = min(digest_threshold, tight_threshold)

    in_subagent = is_subagent or _is_delegated_child()
    can_digest = pol.mode != "off" and pol.max_depth > 0 and not in_subagent

    if size_chars >= digest_threshold and can_digest:
        return PayloadClassification.DIGEST_RECOMMENDED
    if size_chars <= inline_cap:
        return PayloadClassification.INLINE
    return PayloadClassification.SPILL_AND_PAGE


def _clip_outline(header: str, entries: list[str], *, max_entries: int, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(header) >= max_chars:
        return header[: max(0, max_chars - 3)] + "..." if max_chars > 3 else header[:max_chars]

    lines = [header]
    used = len(header)
    shown = 0
    total = len(entries)

    for entry in entries[:max_entries]:
        candidate = f"\n{entry}"
        if used + len(candidate) > max_chars:
            break
        lines.append(entry)
        used += len(candidate)
        shown += 1

    remaining = total - shown
    if remaining > 0:
        more = f"... (+{remaining} more)"
        if used + 1 + len(more) <= max_chars:
            lines.append(more)
        elif len(lines) > 1:
            # Replace last entry with overflow marker so we stay strictly within max_chars.
            while len(lines) > 1 and sum(len(x) for x in lines) + len(lines) - 1 + 1 + len(more) > max_chars:
                lines.pop()
                remaining += 1
                more = f"... (+{remaining} more)"
            if sum(len(x) for x in lines) + len(lines) - 1 + 1 + len(more) <= max_chars:
                lines.append(more)

    result = "\n".join(lines)
    if len(result) > max_chars:
        return result[: max(0, max_chars - 3)] + "..." if max_chars > 3 else result[:max_chars]
    return result


def _split_lf_lines(text: str) -> list[str]:
    """Split strictly on '\\n' (stripping trailing '\\r') to match read_file line numbering."""
    if not text:
        return []
    parts = text.split("\n")
    if parts and parts[-1] == "":
        parts.pop()
    return [line.removesuffix("\r") for line in parts]


def _split_lf_lines_keepends(text: str) -> list[str]:
    """Split strictly on '\\n' while preserving exact character lengths for chunk accounting."""
    if not text:
        return []
    parts = text.split("\n")
    ends_with_nl = parts[-1] == ""
    if ends_with_nl:
        parts.pop()
    last_idx = len(parts) - 1
    return [
        f"{part}\n" if (idx < last_idx or ends_with_nl) else part
        for idx, part in enumerate(parts)
    ]


def _sanitize_outline_text(value: str, max_len: int = 80) -> str:
    """Strip ANSI/control chars, escape XML angle brackets, collapse whitespace, and bound length."""
    cleaned = _ANSI_ESCAPE_RE.sub("", value)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_len <= 0:
        return ""
    if len(cleaned) > max_len:
        if max_len <= 3:
            return cleaned[:max_len]
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _match_md_heading(line: str) -> tuple[str, str] | None:
    match = _MD_HEADING_RE.match(line[:_MAX_HEADING_LINE_CHARS])
    if not match:
        return None
    title = match.group(2).rstrip(" \t").rstrip("#").rstrip(" \t")
    if not title:
        return None
    return match.group(1), title


def _detect_format(text: str, path: str | None) -> str:
    ext = Path(path).suffix.lower() if path else ""
    if ext in _MD_EXTENSIONS:
        return "markdown"
    if ext in _JSON_EXTENSIONS:
        return "json"
    if ext in _CODE_EXTENSIONS:
        return "code"

    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return "json"

    sample_lines = _split_lf_lines(text[:16_384])
    md_hits = sum(1 for ln in sample_lines if _match_md_heading(ln) is not None)
    code_hits = sum(1 for ln in sample_lines if _CODE_DEF_RE.match(ln))
    if code_hits >= 2 and code_hits >= md_hits:
        return "code"
    if md_hits >= 2:
        return "markdown"
    if code_hits >= 1:
        return "code"
    if md_hits >= 1:
        return "markdown"
    return "log"


def _outline_markdown(scan_text: str, total_lines: int, truncated_scan: bool) -> tuple[str, list[str]]:
    entries: list[str] = []
    in_fence = False
    for lineno, line in enumerate(_split_lf_lines(scan_text), start=1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        matched = _match_md_heading(line)
        if matched:
            level, raw_title = matched
            title = _sanitize_outline_text(raw_title, max_len=80)
            if not title:
                continue
            entries.append(f"- L{lineno}: {level} {title}")
    suffix = "+" if truncated_scan else ""
    header = f"Outline (markdown, {total_lines:,}{suffix} lines):"
    return header, entries


def _json_value_summary(value: Any) -> str:
    if isinstance(value, dict):
        return f"object{{{len(value)} keys}}"
    if isinstance(value, list):
        return f"array[{len(value)}]"
    if isinstance(value, str):
        return f"string({len(value):,} chars)"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if value is None:
        return "null"
    return type(value).__name__


def _outline_json(text: str, scan_text: str, total_lines: int, truncated_scan: bool) -> tuple[str, list[str]]:
    suffix = "+" if truncated_scan else ""
    if len(text) <= _MAX_JSON_PARSE_CHARS:
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            header = f"Outline (json object, {len(parsed)} top-level keys, {total_lines:,} lines):"
            entries = [
                f"- {_sanitize_outline_text(str(k), max_len=80)}: {_json_value_summary(v)}"
                for k, v in parsed.items()
            ]
            return header, entries
        if isinstance(parsed, list):
            header = f"Outline (json array, {len(parsed):,} items, {total_lines:,} lines):"
            entries = []
            if parsed:
                first = parsed[0]
                entries.append(f"- item[0]: {_json_value_summary(first)}")
                if isinstance(first, dict):
                    sample_keys = ", ".join(
                        _sanitize_outline_text(str(k), max_len=40)
                        for k in list(first.keys())[:10]
                    )
                    entries.append(f"- item[0] keys: {sample_keys}")
            return header, entries

    # Fallback for JSONL or multi-MB JSON: fast line scan without full parse.
    entries = []
    scan_lines = _split_lf_lines(scan_text)
    first_lineno = 0
    first_nonempty = ""
    for lineno, ln in enumerate(scan_lines, start=1):
        stripped_ln = ln.strip()
        if stripped_ln:
            first_lineno = lineno
            first_nonempty = stripped_ln
            break
    if first_nonempty.startswith("{") and first_nonempty.endswith("}"):
        try:
            first_obj = json.loads(first_nonempty)
        except ValueError:
            first_obj = None
        if isinstance(first_obj, dict):
            header = f"Outline (jsonl, {total_lines:,}{suffix} lines):"
            entries = [
                f"- L{first_lineno} key {_sanitize_outline_text(str(k), max_len=80)}: {_json_value_summary(v)}"
                for k, v in first_obj.items()
            ]
            return header, entries

    for lineno, line in enumerate(scan_lines, start=1):
        match = _JSON_TOP_KEY_RE.match(line)
        if match:
            key = _sanitize_outline_text(match.group(1), max_len=80)
            rest = match.group(2).strip()
            kind = "array" if rest.startswith("[") else "object" if rest.startswith("{") else "value"
            entries.append(f"- L{lineno}: {key} ({kind})")
    header = f"Outline (json, {total_lines:,}{suffix} lines):"
    return header, entries


def _outline_code(scan_text: str, total_lines: int, truncated_scan: bool) -> tuple[str, list[str]]:
    entries: list[str] = []
    for lineno, line in enumerate(_split_lf_lines(scan_text), start=1):
        match = _CODE_DEF_RE.match(line)
        if not match:
            continue
        indent = match.group("indent") or ""
        if len(indent) > 4:
            continue
        sig = _sanitize_outline_text(line, max_len=84)
        if not sig:
            continue
        entries.append(f"- L{lineno}: {sig}")
    suffix = "+" if truncated_scan else ""
    header = f"Outline (code, {total_lines:,}{suffix} lines):"
    return header, entries


def _outline_log(scan_text: str, total_lines: int, truncated_scan: bool) -> tuple[str, list[str]]:
    error_lines: list[int] = []
    warn_count = 0
    first_ts: str | None = None
    last_ts: str | None = None

    for lineno, line in enumerate(_split_lf_lines(scan_text), start=1):
        if _LOG_ERROR_RE.search(line):
            error_lines.append(lineno)
        elif _LOG_WARN_RE.search(line):
            warn_count += 1
        ts_match = _TIMESTAMP_RE.search(line)
        if ts_match:
            ts = _sanitize_outline_text(ts_match.group(0), max_len=40)
            if ts:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts

    suffix = "+" if truncated_scan else ""
    header = f"Outline (text/log, {total_lines:,}{suffix} lines):"
    entries = [f"- errors: {len(error_lines):,}, warnings: {warn_count:,}"]
    if error_lines:
        sample = ", ".join(f"L{n}" for n in error_lines[:8])
        entries.append(f"- first error lines: {sample}")
    if first_ts and last_ts:
        entries.append(f"- timestamps: {first_ts} .. {last_ts}" if first_ts != last_ts else f"- timestamp: {first_ts}")
    return header, entries


def extract_structure_outline(
    text: str,
    *,
    path: str | None = None,
    max_entries: int = 20,
    max_chars: int = 1_200,
) -> str:
    """Extract a compact, bounded, line-indexed structure outline; never raises."""
    try:
        if not isinstance(text, str) or not text or max_entries <= 0 or max_chars <= 0:
            return ""
        truncated_scan = len(text) > _MAX_OUTLINE_SCAN_CHARS
        scan_text = text[:_MAX_OUTLINE_SCAN_CHARS] if truncated_scan else text
        total_lines = scan_text.count("\n") + (0 if scan_text.endswith("\n") else 1)

        fmt = _detect_format(scan_text, path)
        if fmt == "markdown":
            header, entries = _outline_markdown(scan_text, total_lines, truncated_scan)
        elif fmt == "json":
            header, entries = _outline_json(text, scan_text, total_lines, truncated_scan)
        elif fmt == "code":
            header, entries = _outline_code(scan_text, total_lines, truncated_scan)
        else:
            header, entries = _outline_log(scan_text, total_lines, truncated_scan)

        if not entries and fmt != "log":
            header, entries = _outline_log(scan_text, total_lines, truncated_scan)
        return _clip_outline(header, entries, max_entries=max_entries, max_chars=max_chars)
    except Exception:  # health: allow BLE001 -- outline extraction must never raise
        return ""


def _read_text_or_path(text_or_path: str | Path) -> str:
    if isinstance(text_or_path, Path):
        st = os.lstat(text_or_path)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to read non-regular file or symlink: {text_or_path}")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(text_or_path, flags)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"Refusing to read non-regular file: {text_or_path}")
            with os.fdopen(fd, "r", encoding="utf-8-sig", errors="replace") as fh:
                fd = -1
                return fh.read()
        finally:
            if fd >= 0:
                os.close(fd)
    return text_or_path


def _max_line_chars(text: str) -> int:
    """Return the longest line length (excluding trailing CR/LF) in ``text``."""
    if not text:
        return 0
    return max((len(ln) for ln in _split_lf_lines(text)), default=0)


def _visible_line_len(line: str) -> int:
    return len(line[:-1].removesuffix("\r")) if line.endswith("\n") else len(line.removesuffix("\r"))


def plan_digest_chunks(
    text_or_path: str | Path,
    *,
    chunk_chars: int = DEFAULT_DIGEST_CHUNK_CHARS,
    max_chunks: int = DEFAULT_DIGEST_MAX_CHUNKS,
) -> list[DigestChunk]:
    """Split text (or a regular file ``Path``) cleanly on ``\\n`` boundaries into 1-based ``DigestChunk`` ranges."""
    if chunk_chars <= 0 or max_chunks <= 0:
        return []
    text = _read_text_or_path(text_or_path)
    if not text:
        return []

    lines = _split_lf_lines_keepends(text)
    raw_ranges: list[tuple[int, int, int, int]] = []
    start_line = 1
    current_chars = 0
    current_max_line = 0

    for lineno, line in enumerate(lines, start=1):
        line_len = len(line)
        vis_len = _visible_line_len(line)
        if current_chars > 0 and current_chars + line_len > chunk_chars:
            raw_ranges.append((start_line, lineno - 1, current_chars, current_max_line))
            start_line = lineno
            current_chars = line_len
            current_max_line = vis_len
        else:
            current_chars += line_len
            current_max_line = max(current_max_line, vis_len)

    if current_chars > 0:
        raw_ranges.append((start_line, len(lines), current_chars, current_max_line))

    total_chunks = len(raw_ranges)
    covered_chunks = min(total_chunks, max_chunks)
    return [
        DigestChunk(
            index=idx,
            start_line=start,
            end_line=end,
            char_count=chars,
            covered_chunks=covered_chunks,
            total_chunks=total_chunks,
            max_line_chars=max_ln,
        )
        for idx, (start, end, chars, max_ln) in enumerate(raw_ranges[:max_chunks], start=1)
    ]


def build_digest_brief(
    spill_path: str,
    *,
    goal: str = "Extract key findings, facts, and sections relevant to the parent task.",
    chunks: list[DigestChunk],
    policy: DigestPolicy | None = None,
) -> dict[str, Any]:
    """Build a ready-to-pass ``delegate_task`` brief for read-only payload digestion."""
    pol = policy or load_digest_policy()
    covered = chunks[0].covered_chunks if chunks else 0
    total = chunks[0].total_chunks if chunks else 0
    max_line = max((c.max_line_chars for c in chunks), default=0)
    task_goal = f"Digest massive payload at {spill_path}: {goal}"

    if max_line > MAX_READ_FILE_LINE_CHARS:
        total_chars = sum(c.char_count for c in chunks)
        context = (
            f"Target file (READ-ONLY confinement): {spill_path}\n"
            "Constraints:\n"
            f"- Long-line warning: this file contains lines up to {max_line:,} chars, exceeding "
            f"read_file's {MAX_READ_FILE_LINE_CHARS:,}-char line clamp. Do NOT use read_file line "
            "paging (it truncates long lines and yields incomplete coverage).\n"
            f"- Read-only confinement: ONLY inspect {spill_path} using execute_code to parse or "
            f"char/byte-slice the file (e.g. `json.load(open({spill_path!r}, encoding='utf-8-sig'))` for JSON or "
            "`f.seek(offset); f.read(n)` for char slices). Do NOT modify files or spawn subagents "
            "(max_depth=1).\n"
            f"- Budget & stop conditions: at most {pol.max_turns} turns; stop as soon as the goal is "
            "answered or the target file is covered. Never recursively delegate.\n"
            "- Verifiable locators: cite EVERY finding with an exact char/byte range formatted as "
            f"`{spill_path}:<start>-<end>` (or key/record path).\n"
            f"- Coverage reporting: end your response with `Coverage: <read_chars>/{total_chars:,} chars` "
            "(or record count parsed) and list any unread byte/char ranges."
        )
        return {
            "goal": task_goal,
            "context": context,
            "spill_path": spill_path,
            "read_only": True,
            "max_turns": pol.max_turns,
            "max_depth": pol.max_depth,
            "long_lines_detected": True,
            "max_line_chars": max_line,
            "coverage": {"covered_chunks": 0, "total_chunks": 0, "mode": "char_slice"},
        }

    chunk_lines = [
        f"  - Chunk {c.index}/{total}: read_file(path={spill_path!r}, "
        f"offset={c.start_line}, limit={c.end_line - c.start_line + 1}) "
        f"({c.char_count:,} chars, lines {c.start_line}-{c.end_line})"
        for c in chunks
    ]
    chunk_block = "\n".join(chunk_lines) if chunk_lines else "  - (no chunks planned)"
    unplanned_note = (
        f"\nNote: Only the first {covered}/{total} chunks are planned under max_chunks={pol.max_chunks}; "
        "state the unread line range in your coverage line."
        if total > covered
        else ""
    )

    context = (
        f"Target file (READ-ONLY confinement): {spill_path}\n"
        "Constraints:\n"
        f"- Read-only confinement: ONLY inspect {spill_path} using read_file / search_files. "
        "Do NOT modify files, run shell commands, or spawn subagents (max_depth=1).\n"
        f"- Budget & stop conditions: at most {pol.max_turns} turns; stop as soon as the goal is "
        "answered or all assigned chunks are read. Never recursively delegate.\n"
        "- Verifiable locators: cite EVERY finding with an exact line range formatted as "
        f"`{spill_path}:<start>-<end>` (path:start-end).\n"
        f"- Coverage reporting: end your response with `Coverage: <read>/{total} chunks` "
        "(e.g. `Coverage: 4/4 chunks`) and list any unread or skipped ranges.\n\n"
        f"Planned line-aligned chunks ({covered}/{total} chunks):\n"
        f"{chunk_block}{unplanned_note}"
    )

    return {
        "goal": task_goal,
        "context": context,
        "spill_path": spill_path,
        "read_only": True,
        "max_turns": pol.max_turns,
        "max_depth": pol.max_depth,
        "coverage": {"covered_chunks": covered, "total_chunks": total},
    }


def format_large_payload_guidance(
    spill_path: str,
    text: str,
    *,
    context_length: int | None = None,
    used_tokens: int | None = None,
    policy: DigestPolicy | None = None,
) -> str:
    """Return compact TOC + paged-read + isolated-digest guidance when ``digest_recommended``."""
    pol = policy or load_digest_policy()
    classification = classify_payload(
        len(text),
        context_length=context_length,
        used_tokens=used_tokens,
        policy=pol,
    )
    if classification != PayloadClassification.DIGEST_RECOMMENDED:
        return ""

    outline = extract_structure_outline(text, path=spill_path)
    max_line = _max_line_chars(text)
    parts: list[str] = []
    if outline:
        parts.append(outline)

    if max_line > MAX_READ_FILE_LINE_CHARS:
        parts.append(
            f"Large payload navigation ({len(text):,} chars, max line {max_line:,} chars, mode={pol.mode}):\n"
            f"- Long-line warning: this file contains lines exceeding read_file's "
            f"{MAX_READ_FILE_LINE_CHARS:,}-char line clamp; do NOT rely on read_file line paging "
            "(it truncates long lines).\n"
            f"- Targeted inspection: use execute_code to parse or char-slice {spill_path!r} "
            f"(e.g. `json.load(open({spill_path!r}, encoding='utf-8-sig'))` for JSON, or `f.seek(offset); f.read(n)`).\n"
            f"- Holistic digestion: delegate_task to one read-only subagent confined to {spill_path} "
            f"(max_turns={pol.max_turns}, no nested delegation) using execute_code to parse or "
            f"char-slice the file, citing `{spill_path}:<start>-<end>` byte/char offsets and reporting "
            "bytes/chars covered."
        )
        return "\n\n".join(parts)

    chunks = plan_digest_chunks(text, chunk_chars=pol.chunk_chars, max_chunks=pol.max_chunks)
    covered = chunks[0].covered_chunks if chunks else 0
    total = chunks[0].total_chunks if chunks else 0
    first_limit = (chunks[0].end_line - chunks[0].start_line + 1) if chunks else 200

    parts.append(
        f"Large payload navigation ({len(text):,} chars, {total} chunk(s), mode={pol.mode}):\n"
        f"- Targeted read: read_file(path={spill_path!r}, offset=1, limit={min(first_limit, 400)}) "
        "or narrow with search_files.\n"
        f"- Holistic digestion: delegate_task to one read-only subagent confined to {spill_path} "
        f"(plan: {covered}/{total} chunks, max_turns={pol.max_turns}, no nested delegation), "
        f"requiring `{spill_path}:<start>-<end>` locators and `M/{total} chunks` coverage."
    )
    return "\n\n".join(parts)
