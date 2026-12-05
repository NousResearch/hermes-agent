"""Deterministic, injection-safe structural previews for oversized JSON tool results.

Pure stdlib module with no I/O or global state. Turns large minified JSON arrays
and wrapped record lists into a bounded structural summary (exact path, total count,
full key union, true all-row constants, sibling metadata, and JSON-encoded sample
rows) so the model can write one targeted filter instead of paging raw JSON lines.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

_MAX_SCAN_RECORDS = 10_000
_MAX_CONSTANT_JSON_CHARS = 40
_MAX_CONSTANTS_LINE_CHARS = 180
_MAX_FIELDS_LINE_CHARS = 240
_MAX_SIBLINGS_LINE_CHARS = 220
_MAX_CELL_STR_CHARS = 56
_MAX_NESTED_INLINE_CHARS = 32
_MAX_INLINE_CONTAINER_ITEMS = 4
_MAX_SAMPLE_ROWS = 8
_MAX_HINT_SEGMENT_CHARS = 48
_MAX_HINT_PATH_CHARS = 96
_PROSE_FIELD_MIN_CHARS = 2_000
_PROSE_WRAPPER_MAX_ITEMS = 5
_PRIORITY_SIBLING_KEYS = ("has_more", "next_cursor", "next_page", "cursor", "total")
_SAFE_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


@dataclass(frozen=True)
class StructuredPreview:
    """Bounded structural preview of a JSON payload plus its file-backed query hint."""

    text: str
    has_more: bool
    query_hint: str


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def _safe_key(key: str) -> str:
    return key if _SAFE_IDENT_RE.match(key) else json.dumps(key, ensure_ascii=False)


def _json_path_segment(key: str) -> str:
    if _SAFE_IDENT_RE.match(key):
        return f".{key}"
    return f"[{json.dumps(key, ensure_ascii=False)}]"


def _py_path_expr(path_keys: tuple[str, ...]) -> str:
    expr = "data"
    for key in path_keys:
        expr += f"[{json.dumps(key, ensure_ascii=False)}]"
    return expr


def _json_path_str(path_keys: tuple[str, ...]) -> str:
    return "$" + "".join(_json_path_segment(k) for k in path_keys)


def _path_is_hint_safe(path_keys: tuple[str, ...], path_str: str) -> bool:
    return (
        len(path_str) <= _MAX_HINT_PATH_CHARS
        and all(_SAFE_IDENT_RE.match(k) is not None and len(k) <= _MAX_HINT_SEGMENT_CHARS for k in path_keys)
    )


def _small_flat_container_json(value: dict[str, Any] | list[Any], max_chars: int) -> str | None:
    if len(value) > _MAX_INLINE_CONTAINER_ITEMS:
        return None
    items = value.values() if isinstance(value, dict) else value
    for item in items:
        if isinstance(item, (dict, list)):
            return None
        if isinstance(item, str) and len(item) > max_chars:
            return None
    if isinstance(value, dict) and any(len(str(k)) > max_chars for k in value):
        return None
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return encoded if len(encoded) <= max_chars else None


def _compact_scalar(value: Any, max_str: int = _MAX_CELL_STR_CHARS) -> Any:
    if isinstance(value, str):
        if len(value) <= max_str:
            return value
        return value[: max(1, max_str - 3)] + "..."
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return value if _small_flat_container_json(value, _MAX_NESTED_INLINE_CHARS) is not None else f"{{{len(value)} keys}}"
    if isinstance(value, list):
        return value if _small_flat_container_json(value, _MAX_NESTED_INLINE_CHARS) is not None else f"[{len(value)} items]"
    return str(value)[:max_str]


def _is_dict_record_list(value: Any) -> bool:
    if not isinstance(value, list) or len(value) < 2:
        return False
    probe = value[:50]
    dict_count = sum(1 for item in probe if isinstance(item, dict))
    return dict_count * 5 >= len(probe) * 4


def _estimated_list_footprint(items: list[Any]) -> int:
    sample = items[:5]
    sample_chars = sum(len(json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False)) for item in sample)
    return int((sample_chars / max(1, len(sample))) * len(items))


def _long_prose_chars(obj: Any, depth: int = 0) -> int:
    if depth > 3:
        return 0
    if isinstance(obj, str):
        if len(obj) >= _PROSE_FIELD_MIN_CHARS and (" " in obj or "\n" in obj):
            return len(obj)
        return 0
    if isinstance(obj, dict):
        if "exit_code" in obj:
            return 0
        return sum(_long_prose_chars(v, depth + 1) for v in obj.values())
    if isinstance(obj, list) and len(obj) <= _PROSE_WRAPPER_MAX_ITEMS:
        return sum(_long_prose_chars(item, depth + 1) for item in obj)
    return 0


def _is_prose_dominated_wrapper(data: Any, raw_len: int) -> bool:
    if raw_len <= 0:
        return False
    if isinstance(data, dict) and "exit_code" in data:
        return False
    if isinstance(data, list) and len(data) > _PROSE_WRAPPER_MAX_ITEMS:
        return False
    prose_chars = _long_prose_chars(data)
    return prose_chars * 5 >= raw_len * 3


def is_prose_dominated_json(raw_text: str) -> bool:
    """True when *raw_text* is a small JSON wrapper dominated by long prose fields (e.g. ``web_extract``)."""
    if not isinstance(raw_text, str):
        return False
    stripped = raw_text.lstrip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        data = json.loads(stripped, parse_float=_parse_finite_float, parse_constant=_reject_nonfinite)
    except (ValueError, RecursionError):
        return False
    if not isinstance(data, (dict, list)) or not data:
        return False
    return _is_prose_dominated_wrapper(data, len(raw_text))


def _find_primary_table(data: Any, raw_len: int) -> tuple[tuple[str, ...], list[Any], dict[str, Any]] | None:
    if _is_dict_record_list(data):
        return (), data, {}
    if not isinstance(data, dict):
        return None

    best_footprint = -1
    best_path: tuple[str, ...] = ()
    best_records: list[Any] | None = None
    best_parent: dict[str, Any] | None = None

    for key, val in data.items():
        if _is_dict_record_list(val):
            fp = _estimated_list_footprint(val)
            if fp > best_footprint:
                best_footprint, best_path, best_records, best_parent = fp, (key,), val, None
        elif isinstance(val, dict):
            for sub_key, sub_val in val.items():
                if _is_dict_record_list(sub_val):
                    fp = _estimated_list_footprint(sub_val)
                    if fp > best_footprint:
                        best_footprint, best_path, best_records, best_parent = fp, (key, sub_key), sub_val, val

    if best_records is None:
        return None
    if len(best_records) < 3 and best_footprint < raw_len // 4:
        return None

    top_key = best_path[0]
    siblings: dict[str, Any] = {k: v for k, v in data.items() if k != top_key}
    if best_parent is not None and len(best_path) == 2:
        sub_key = best_path[1]
        for sk, sv in best_parent.items():
            if sk != sub_key:
                siblings[f"{_safe_key(top_key)}.{_safe_key(sk)}"] = sv
    return best_path, best_records, siblings


def _format_siblings(siblings: dict[str, Any]) -> str:
    if not siblings:
        return ""
    ordered = sorted(
        siblings.items(),
        key=lambda kv: (
            0 if (kv[0] in _PRIORITY_SIBLING_KEYS or kv[0].endswith(".has_more")) else 1
        ),
    )
    parts: list[str] = []
    used = 0
    for key, val in ordered:
        display_key = "has_more" if key.endswith(".has_more") and val is True else str(key)
        val_json = json.dumps(_compact_scalar(val, max_str=48), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        rendered = f"{json.dumps(display_key, ensure_ascii=False)}: {val_json}"
        added = len(rendered) + (2 if parts else 0)
        if used + added > _MAX_SIBLINGS_LINE_CHARS:
            remaining = len(siblings) - len(parts)
            if remaining > 0:
                parts.append(f"+{remaining} more")
            break
        parts.append(rendered)
        used += added
    return f"siblings: {', '.join(parts)}" if parts else ""


def _constant_candidate_json(val: Any) -> str | None:
    if isinstance(val, (dict, list)):
        return _small_flat_container_json(val, _MAX_CONSTANT_JSON_CHARS)
    if isinstance(val, str) and len(val) > _MAX_CONSTANT_JSON_CHARS:
        return None
    encoded = json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return encoded if len(encoded) <= _MAX_CONSTANT_JSON_CHARS else None


def _scan_table_schema(records: list[Any]) -> tuple[list[str], dict[str, Any], bool]:
    total = len(records)
    scanned_all = total <= _MAX_SCAN_RECORDS
    pool = records if scanned_all else records[:_MAX_SCAN_RECORDS]

    keys_seen: dict[str, None] = {}
    dict_count = 0
    first_dict: dict[str, Any] | None = None
    const_candidates: dict[str, tuple[Any, str]] = {}

    for item in pool:
        if not isinstance(item, dict):
            const_candidates.clear()
            continue
        dict_count += 1
        for k in item:
            if k not in keys_seen:
                keys_seen[k] = None
        if not scanned_all:
            continue
        if first_dict is None:
            first_dict = item
            for k, v in item.items():
                if (encoded := _constant_candidate_json(v)) is not None:
                    const_candidates[k] = (v, encoded)
        elif const_candidates:
            dropped = [
                k for k, (_, expected_encoded) in const_candidates.items()
                if k not in item or _constant_candidate_json(item[k]) != expected_encoded
            ]
            for k in dropped:
                del const_candidates[k]

    all_keys = list(keys_seen)
    constants: dict[str, Any] = {}
    if scanned_all and dict_count == total and len(all_keys) > 1 and const_candidates:
        budget = _MAX_CONSTANTS_LINE_CHARS
        used = 2
        for k, (val, encoded) in const_candidates.items():
            if len(constants) >= len(all_keys) - 1:
                break
            entry_len = len(json.dumps(k, ensure_ascii=False)) + 1 + len(encoded) + (1 if constants else 0)
            if used + entry_len > budget:
                break
            constants[k] = val
            used += entry_len
    return all_keys, constants, scanned_all


def _format_fields_line(all_keys: list[str], scanned_all: bool) -> str:
    if not all_keys:
        return ""
    suffix = "" if scanned_all else f" (first {_MAX_SCAN_RECORDS:,} rows)"
    prefix = f"fields ({len(all_keys)}){suffix}: "
    shown: list[str] = []
    used = len(prefix)
    for k in all_keys:
        safe = _safe_key(str(k))
        added = len(safe) + (2 if shown else 0)
        if used + added > _MAX_FIELDS_LINE_CHARS:
            shown.append(f"+{len(all_keys) - len(shown)} more")
            break
        shown.append(safe)
        used += added
    return prefix + ", ".join(shown)


def _compact_row_json(row: Any, drop_keys: set[str], max_row_chars: int) -> str:
    if not isinstance(row, dict):
        encoded = json.dumps(_compact_scalar(row), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(encoded) <= max_row_chars:
            return encoded
        return json.dumps(f"<{type(row).__name__}, {len(encoded)} chars>", ensure_ascii=False)
    projected = {k: _compact_scalar(v) for k, v in row.items() if k not in drop_keys}
    full = json.dumps(projected, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(full) <= max_row_chars:
        return full
    trimmed: dict[str, Any] = {}
    items = list(projected.items())
    for idx, (k, v) in enumerate(items):
        candidate = {**trimmed, k: v}
        remaining = len(items) - idx - 1
        if remaining > 0:
            candidate["_more_keys"] = remaining
        encoded = json.dumps(candidate, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(encoded) > max_row_chars:
            if not trimmed:
                short_val = _compact_scalar(v, max_str=24)
                fallback = {k: short_val, "_more_keys": max(0, len(items) - 1)}
                s = json.dumps(fallback, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                if len(s) <= max_row_chars:
                    return s
                return json.dumps({"_omitted_fields": len(items)}, ensure_ascii=False, separators=(",", ":"))
            break
        trimmed[k] = v
    rem = len(items) - len(trimmed)
    if rem > 0:
        trimmed["_more_keys"] = rem
    return json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _render_table_preview(
    path_keys: tuple[str, ...],
    records: list[Any],
    siblings: dict[str, Any],
    max_chars: int,
) -> StructuredPreview:
    total = len(records)
    path_str = _json_path_str(path_keys)
    display_path = path_str if len(path_str) <= _MAX_HINT_PATH_CHARS else f"{path_str[: _MAX_HINT_PATH_CHARS - 3]}..."
    all_keys, constants, scanned_all = _scan_table_schema(records)

    meta_lines: list[str] = []
    if sibling_line := _format_siblings(siblings):
        meta_lines.append(sibling_line)
    if fields_line := _format_fields_line(all_keys, scanned_all):
        meta_lines.append(fields_line)
    if constants:
        const_json = json.dumps(constants, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        meta_lines.append(f"same in all {total:,} rows: {const_json}")

    def _header(shown_count: int) -> str:
        if shown_count > 0:
            return (
                f"JSON {display_path}[{total:,}] (showing rows 1-{shown_count} of {total:,} — "
                "partial preview; do not extrapolate from sample rows)"
            )
        return f"JSON {display_path}[{total:,}] (schema-only preview; do not extrapolate)"

    def _footer(remaining_count: int) -> str:
        return f"... ({remaining_count:,} more records in {display_path})"

    fixed_len = len(_header(total)) + sum(len(line) + 1 for line in meta_lines) + len(_footer(total)) + 2

    drop_keys = set(constants)
    row_lines: list[str] = []
    remaining_budget = max_chars - fixed_len
    per_row_cap = max(120, min(320, remaining_budget))

    for record in records[:_MAX_SAMPLE_ROWS]:
        if remaining_budget < 40:
            break
        row_cap = min(per_row_cap, remaining_budget - (1 if row_lines else 0))
        row_str = _compact_row_json(record, drop_keys, max_row_chars=row_cap)
        cost = len(row_str) + (1 if row_lines else 0)
        if cost > remaining_budget:
            break
        row_lines.append(row_str)
        remaining_budget -= cost

    shown = len(row_lines)
    lines = [_header(shown), *meta_lines, *row_lines]
    has_more = shown < total
    if has_more:
        lines.append(_footer(total - shown))
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max(1, max_chars - 3)] + "..."
    if _path_is_hint_safe(path_keys, path_str):
        py_expr = _py_path_expr(path_keys)
        hint = (
            f"Structured JSON ({path_str}, {total:,} records): filter or aggregate directly with "
            f"execute_code (Python json.load, access {py_expr}) rather than paging raw JSON lines."
        )
    else:
        hint = (
            f"Structured JSON ({total:,} records): inspect the top-level keys and filter or aggregate "
            "directly with execute_code (Python json.load) rather than paging raw JSON lines."
        )
    return StructuredPreview(text=text, has_more=has_more, query_hint=hint)


def _describe_value(val: Any) -> str:
    if isinstance(val, dict):
        sample_keys = [_safe_key(str(k)) for k in list(val.keys())[:5]]
        extra = f", +{len(val) - 5}" if len(val) > 5 else ""
        keys_str = ", ".join(sample_keys)
        return f"{{{len(val)} keys: {keys_str}{extra}}}" if sample_keys else "{}"
    if isinstance(val, list):
        if not val:
            return "[]"
        first = val[0]
        if isinstance(first, dict):
            sample_keys = [_safe_key(str(k)) for k in list(first.keys())[:4]]
            extra = f", +{len(first) - 4}" if len(first) > 4 else ""
            return f"[{len(val):,} objects; keys: {', '.join(sample_keys)}{extra}]"
        return f"[{len(val):,} {type(first).__name__}s]"
    return json.dumps(_compact_scalar(val, max_str=64), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _render_dict_preview(data: dict[str, Any], max_chars: int) -> StructuredPreview:
    header = f"JSON object ({len(data):,} keys — structural overview; inspect the full data)"
    lines = [header]
    used = len(header)
    shown = 0
    for key, val in data.items():
        line = f"  {json.dumps(str(key), ensure_ascii=False)}: {_describe_value(val)}"
        if used + len(line) + 1 > max_chars - 36:
            break
        lines.append(line)
        used += len(line) + 1
        shown += 1
    if shown < len(data):
        lines.append(f"  ... (+{len(data) - shown:,} more keys)")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max(1, max_chars - 3)] + "..."
    hint = "Structured JSON object: inspect keys directly with execute_code (Python json.load)."
    return StructuredPreview(text=text, has_more=True, query_hint=hint)


def _render_primitive_array_preview(data: list[Any], max_chars: int) -> StructuredPreview:
    total = len(data)
    elem_type = type(data[0]).__name__ if data else "item"
    header = f"JSON $[{total:,}] ({elem_type} array — partial preview; inspect the full data)"
    items_out: list[str] = []
    used = len(header) + 40
    for item in data[:40]:
        encoded = json.dumps(_compact_scalar(item, max_str=64), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if used + len(encoded) + 2 > max_chars:
            break
        items_out.append(encoded)
        used += len(encoded) + 2
    body = "[" + ", ".join(items_out) + (f", ... (+{total - len(items_out):,} more)]" if len(items_out) < total else "]")
    text = f"{header}\n{body}"
    if len(text) > max_chars:
        text = text[: max(1, max_chars - 3)] + "..."
    hint = f"Structured JSON array ({total:,} items): filter directly with execute_code (Python json.load)."
    return StructuredPreview(text=text, has_more=len(items_out) < total, query_hint=hint)


def structured_json_preview(raw_text: str, max_chars: int = 1500) -> StructuredPreview | None:
    """Return a bounded structural preview when *raw_text* is an oversized JSON container."""
    if not isinstance(raw_text, str) or len(raw_text) <= max_chars:
        return None
    stripped = raw_text.lstrip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        data = json.loads(stripped, parse_float=_parse_finite_float, parse_constant=_reject_nonfinite)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, (dict, list)) or not data:
        return None
    if _is_prose_dominated_wrapper(data, len(raw_text)):
        return None

    try:
        table = _find_primary_table(data, len(raw_text))
        if table is not None:
            path_keys, records, siblings = table
            return _render_table_preview(path_keys, records, siblings, max_chars)
        if isinstance(data, dict):
            return _render_dict_preview(data, max_chars)
        return _render_primitive_array_preview(data, max_chars)
    except (ValueError, TypeError, RecursionError):
        return None
