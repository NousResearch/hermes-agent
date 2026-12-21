#!/usr/bin/env python3
"""Diff ruff + ty diagnostic reports between two git refs.

Produces a Markdown summary suitable for `$GITHUB_STEP_SUMMARY` and for PR
comments. When ``--line-map`` is supplied, matches each base diagnostic to its
surviving head line through the diff hunks so line-only shifts stay
grandfathered while fixing one error cannot mask a new error elsewhere in the
same file.

Usage:
    lint_diff.py \\
        --base-ruff base/ruff.json --head-ruff head/ruff.json \\
        --base-ty   base/ty.json   --head-ty   head/ty.json \\
        [--base-ref origin/main] [--head-ref HEAD]

Any of the four --{base,head}-{ruff,ty} files may be missing or empty; in that
case the tool treats it as "0 diagnostics" (e.g. if base/main doesn't have the
config yet, or a tool crashed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_NON_BLOCKING_SEVERITIES = frozenset({"minor", "info"})
_MAX_ANNOTATIONS = 50


def _load_json(path: Path | None) -> list[dict]:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        print(f"warning: could not parse {path}: {exc}", file=sys.stderr)
        return []
    if not isinstance(data, list):
        return []
    return data


def _load_rename_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        print(f"warning: could not parse {path}: {exc}", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(old).replace("\\", "/"): str(new).replace("\\", "/")
        for old, new in data.items()
        if isinstance(old, str) and isinstance(new, str)
    }


Hunk = tuple[int, int, int, int]
LineMap = dict[str, list[Hunk]]


@dataclass(frozen=True)
class LineMeta:
    sig: str
    prev: str = ""
    next: str = ""
    lhs: str = ""
    names: frozenset[str] = frozenset()
    lits: frozenset[str] = frozenset()
    moved: bool = False


LineTokens = dict[str, dict[int, LineMeta]]


def _load_line_map(path: Path | None) -> LineMap | None:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        print(f"warning: could not parse {path}: {exc}", file=sys.stderr)
        return None
    if not isinstance(data, dict):
        return None
    out: LineMap = {}
    for raw_path, raw_hunks in data.items():
        if not isinstance(raw_path, str) or not isinstance(raw_hunks, list):
            continue
        parsed: list[Hunk] = []
        for h in raw_hunks:
            if isinstance(h, list) and len(h) == 4 and all(isinstance(v, int) for v in h):
                parsed.append((h[0], h[1], h[2], h[3]))
        out[raw_path.replace("\\", "/")] = parsed
    return out


def _parse_line_meta(raw: object) -> LineMeta | None:
    if isinstance(raw, str):
        return LineMeta(sig=raw) if raw else None
    if not isinstance(raw, dict):
        return None
    sig = raw.get("sig")
    if not isinstance(sig, str) or not sig:
        return None
    names_raw = raw.get("names")
    lits_raw = raw.get("lits")
    return LineMeta(
        sig=sig,
        prev=str(raw.get("prev") or ""),
        next=str(raw.get("next") or ""),
        lhs=str(raw.get("lhs") or ""),
        names=frozenset(str(x) for x in names_raw) if isinstance(names_raw, list) else frozenset(),
        lits=frozenset(str(x) for x in lits_raw) if isinstance(lits_raw, list) else frozenset(),
        moved=bool(raw.get("moved")),
    )


def _parse_token_table(raw: object) -> LineTokens:
    if not isinstance(raw, dict):
        return {}
    out: LineTokens = {}
    for raw_path, raw_lines in raw.items():
        if not isinstance(raw_path, str) or not isinstance(raw_lines, dict):
            continue
        parsed: dict[int, LineMeta] = {}
        for k, meta_raw in raw_lines.items():
            meta = _parse_line_meta(meta_raw)
            if meta is None:
                continue
            try:
                lineno = int(k)
            except (TypeError, ValueError):
                continue
            if lineno > 0:
                parsed[lineno] = meta
        if parsed:
            out[raw_path.replace("\\", "/")] = parsed
    return out


def _load_line_tokens(path: Path | None) -> tuple[LineTokens, LineTokens]:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return {}, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        print(f"warning: could not parse {path}: {exc}", file=sys.stderr)
        return {}, {}
    if not isinstance(data, dict):
        return {}, {}
    return _parse_token_table(data.get("base")), _parse_token_table(data.get("head"))


def _hunk_of(line: int, hunks: list[Hunk] | None, side: Literal["base", "head"]) -> int | None:
    """Return the index of the modified hunk containing 1-indexed ``line`` on ``side``, or ``None``."""
    if line <= 0 or not hunks:
        return None
    for idx, (b_start, b_count, h_start, h_count) in enumerate(hunks):
        if side == "base":
            if b_count > 0 and b_start <= line < b_start + b_count:
                return idx
        elif h_count > 0 and h_start <= line < h_start + h_count:
            return idx
    return None


def _map_base_line(line: int, hunks: list[Hunk] | None) -> int | None:
    """Map a 1-indexed base line through ``-U0`` hunks; return ``None`` if modified or deleted."""
    if line <= 0 or not hunks:
        return line
    delta = 0
    for b_start, b_count, _h_start, h_count in hunks:
        if b_count == 0:
            if line > b_start:
                delta += h_count
            else:
                break
        else:
            if line < b_start:
                break
            if line < b_start + b_count:
                return None
            delta += h_count - b_count
    return line + delta


def _normalize_ruff(entries: list[dict]) -> list[dict]:
    """Ruff JSON: {code, filename, location.row, message}."""
    out: list[dict] = []
    for e in entries:
        code = e.get("code") or "unknown"
        # ruff emits absolute paths; relativize to repo root if possible
        filename = e.get("filename", "")
        try:
            filename = os.path.relpath(filename)
        except ValueError:
            pass
        line = (e.get("location") or {}).get("row", 0)
        out.append(
            {
                "tool": "ruff",
                "rule": code,
                "path": filename.replace("\\", "/"),
                "line": line,
                "message": e.get("message", ""),
                "severity": "major",
            }
        )
    return out


def _normalize_ty(entries: list[dict]) -> list[dict]:
    """ty gitlab JSON: {check_name, severity, location.path, location.positions.begin.line, description}."""
    out: list[dict] = []
    for e in entries:
        loc = e.get("location") or {}
        begin = (loc.get("positions") or {}).get("begin") or {}
        out.append(
            {
                "tool": "ty",
                "rule": e.get("check_name", "unknown"),
                "path": str(loc.get("path", "")).replace("\\", "/"),
                "line": begin.get("line", 0),
                "message": e.get("description", ""),
                "severity": str(e.get("severity") or "major").lower(),
            }
        )
    return out


def _apply_renames(entries: list[dict], renames: dict[str, str]) -> list[dict]:
    if not renames:
        return entries
    return [
        {**d, "path": renames[d["path"]]} if d["path"] in renames else d
        for d in entries
    ]


def _key(d: dict) -> tuple[str, str, str]:
    """Stable diagnostic identity across commits: (path, rule, message)."""
    # Omit line so unrelated edits above an issue don't flag it as new.
    return (d["path"], d["rule"], d["message"])


def _sort_key(d: dict) -> tuple[str, int, str, str]:
    return (d["path"], int(d.get("line") or 0), d["rule"], d["message"])


def _group_sort_key(k: tuple) -> tuple:
    if len(k) == 4:
        path, loc, rule, msg = k
        loc_key = (0, loc) if isinstance(loc, int) else (1, loc[1])
        return (path, loc_key, rule, msg)
    return k


def _meta_of(d: dict, tokens: LineTokens | None) -> LineMeta | None:
    if not tokens:
        return None
    return tokens.get(d["path"], {}).get(int(d.get("line") or 0))


def _statement_affinity(bm: LineMeta, hm: LineMeta) -> int:
    """Score (>0) if two hunk-local diagnostics belong to the same edited/split statement, else 0."""
    if bm.sig == hm.sig:
        return 10_000
    if bm.lhs and hm.lhs and bm.lhs != hm.lhs:
        return 0
    if bm.names and hm.names:
        return len(bm.names & hm.names)
    if bm.lits and hm.lits:
        return len(bm.lits & hm.lits)
    return 0


def _match_hunk_group(
    b_list: list[dict],
    h_list: list[dict],
    base_tokens: LineTokens | None,
    head_tokens: LineTokens | None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Pair diagnostics inside one modified hunk by statement identity when line metadata is present."""
    if not base_tokens or not head_tokens:
        overlap = min(len(b_list), len(h_list))
        return h_list[overlap:], b_list[overlap:], h_list[:overlap]

    b_metas = [_meta_of(d, base_tokens) for d in b_list]
    h_metas = [_meta_of(d, head_tokens) for d in h_list]
    candidates: list[tuple[int, int, int]] = []
    for bi, bm in enumerate(b_metas):
        for hi, hm in enumerate(h_metas):
            if bm is None or hm is None:
                score = 1
            else:
                score = _statement_affinity(bm, hm)
            if score > 0:
                candidates.append((-score, bi, hi))
    candidates.sort()

    used_b: set[int] = set()
    used_h: set[int] = set()
    matched_h: list[dict] = []
    for _, bi, hi in candidates:
        if bi in used_b or hi in used_h:
            continue
        used_b.add(bi)
        used_h.add(hi)
        matched_h.append(h_list[hi])

    rem_new = [h for i, h in enumerate(h_list) if i not in used_h]
    rem_fixed = [b for i, b in enumerate(b_list) if i not in used_b]
    return rem_new, rem_fixed, matched_h


def _context_score(bm: LineMeta, hm: LineMeta) -> int:
    """Score (>0) when moved-line evidence holds: neighbor continuity, isolated file, or named statement."""
    neighbors = int(bool(bm.prev and bm.prev == hm.prev)) + int(bool(bm.next and bm.next == hm.next))
    if neighbors:
        return neighbors + 1
    isolated = (not bm.prev and not bm.next) or (not hm.prev and not hm.next)
    if isolated or bm.lhs or bm.names:
        return 1
    return 0


def _pair_moved(
    new: list[dict],
    fixed: list[dict],
    base_tokens: LineTokens | None,
    head_tokens: LineTokens | None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Pair leftover new/fixed moved lines across diffed files sharing (rule, message, line + neighbor context)."""
    if not new or not fixed or not base_tokens or not head_tokens:
        return new, fixed, []

    fixed_groups: dict[tuple[str, str, str], list[tuple[dict, LineMeta]]] = defaultdict(list)
    rem_fixed: list[dict] = []
    for d in sorted(fixed, key=_sort_key):
        meta = _meta_of(d, base_tokens)
        if meta is not None and meta.moved and meta.sig:
            fixed_groups[(d["rule"], d["message"], meta.sig)].append((d, meta))
        else:
            rem_fixed.append(d)

    new_groups: dict[tuple[str, str, str], list[tuple[dict, LineMeta]]] = defaultdict(list)
    rem_new: list[dict] = []
    for d in sorted(new, key=_sort_key):
        meta = _meta_of(d, head_tokens)
        if meta is not None and meta.moved and meta.sig:
            new_groups[(d["rule"], d["message"], meta.sig)].append((d, meta))
        else:
            rem_new.append(d)

    moved: list[dict] = []
    for k in sorted(set(fixed_groups) | set(new_groups)):
        f_items = fixed_groups.get(k, [])
        n_items = new_groups.get(k, [])
        pairs = [
            (-score, fi, ni)
            for fi, (_, bm) in enumerate(f_items)
            for ni, (_, hm) in enumerate(n_items)
            if (score := _context_score(bm, hm)) > 0
        ]
        pairs.sort()
        used_f: set[int] = set()
        used_n: set[int] = set()
        for _, fi, ni in pairs:
            if fi in used_f or ni in used_n:
                continue
            used_f.add(fi)
            used_n.add(ni)
            moved.append(n_items[ni][0])
        rem_new.extend(d for i, (d, _) in enumerate(n_items) if i not in used_n)
        rem_fixed.extend(d for i, (d, _) in enumerate(f_items) if i not in used_f)
    return sorted(rem_new, key=_sort_key), sorted(rem_fixed, key=_sort_key), moved


def _diff(
    base: list[dict],
    head: list[dict],
    line_map: LineMap | None = None,
    *,
    base_tokens: LineTokens | None = None,
    head_tokens: LineTokens | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Diff diagnostics by mapped line/hunk when ``line_map`` is given, with a token-move 2nd pass."""
    base_groups: dict[tuple, list[dict]] = defaultdict(list)
    head_groups: dict[tuple, list[dict]] = defaultdict(list)
    fixed: list[dict] = []
    for d in sorted(base, key=_sort_key):
        if line_map is None:
            base_groups[_key(d)].append(d)
            continue
        line = int(d.get("line") or 0)
        hunks = line_map.get(d["path"])
        hunk_idx = _hunk_of(line, hunks, "base")
        if hunk_idx is not None:
            loc: int | tuple[str, int] = ("hunk", hunk_idx)
        else:
            mapped = _map_base_line(line, hunks)
            loc = mapped if mapped is not None else line
        base_groups[(d["path"], loc, d["rule"], d["message"])].append(d)
    for d in sorted(head, key=_sort_key):
        if line_map is None:
            head_groups[_key(d)].append(d)
            continue
        line = int(d.get("line") or 0)
        hunks = line_map.get(d["path"])
        hunk_idx = _hunk_of(line, hunks, "head")
        loc = ("hunk", hunk_idx) if hunk_idx is not None else line
        head_groups[(d["path"], loc, d["rule"], d["message"])].append(d)

    new: list[dict] = []
    unchanged: list[dict] = []
    for k in sorted(set(base_groups) | set(head_groups), key=_group_sort_key):
        b_list = base_groups.get(k, [])
        h_list = head_groups.get(k, [])
        is_hunk = len(k) == 4 and isinstance(k[1], tuple)
        if is_hunk and b_list and h_list:
            g_new, g_fixed, g_same = _match_hunk_group(b_list, h_list, base_tokens, head_tokens)
            unchanged.extend(g_same)
            new.extend(g_new)
            fixed.extend(g_fixed)
        else:
            overlap = min(len(b_list), len(h_list))
            unchanged.extend(h_list[:overlap])
            if len(h_list) > overlap:
                new.extend(h_list[overlap:])
            if len(b_list) > overlap:
                fixed.extend(b_list[overlap:])

    new, fixed, moved = _pair_moved(new, fixed, base_tokens, head_tokens)
    unchanged.extend(moved)
    return sorted(new, key=_sort_key), sorted(fixed, key=_sort_key), unchanged


def _is_excluded_path(path: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _is_blocking_ty(
    entry: dict,
    ignore_rules: frozenset[str],
    exclude_prefixes: tuple[str, ...],
) -> bool:
    if entry.get("severity") in _NON_BLOCKING_SEVERITIES:
        return False
    if entry["rule"] in ignore_rules:
        return False
    return not _is_excluded_path(entry["path"], exclude_prefixes)


def _escape_gha_prop(value: str) -> str:
    return (
        value.replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def _escape_gha_data(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _emit_blocking_ty_errors(blocking: list[dict]) -> None:
    gha = os.environ.get("GITHUB_ACTIONS") == "true"
    for idx, e in enumerate(blocking):
        line = int(e.get("line") or 1)
        print(f"{e['path']}:{line}: [{e['rule']}] {e['message']}", file=sys.stderr)
        if gha and idx < _MAX_ANNOTATIONS:
            prop_file = _escape_gha_prop(e["path"])
            prop_title = _escape_gha_prop(f"ty ({e['rule']})")
            data = _escape_gha_data(e["message"])
            print(f"::error file={prop_file},line={line},title={prop_title}::{data}")
    print(
        f"ty gate failed: {len(blocking)} new blocking type error(s) in first-party/stdlib typing "
        "(isolated analysis env does not typecheck third-party SDK imports). "
        "Fix them or suppress a verified false positive with `# ty: ignore[<rule>]`.",
        file=sys.stderr,
    )


def _rule_counts(entries: list[dict]) -> list[tuple[str, int]]:
    return Counter(e["rule"] for e in entries).most_common()


def _section(title: str, entries: list[dict], limit: int = 25) -> str:
    if not entries:
        return f"**{title}:** none\n"
    lines = [f"**{title} ({len(entries)}):**\n"]
    # Group by rule for readability
    counts = _rule_counts(entries)
    lines.append("| Rule | Count |")
    lines.append("| --- | ---: |")
    for rule, count in counts[:15]:
        lines.append(f"| `{rule}` | {count} |")
    if len(counts) > 15:
        lines.append(f"| _+{len(counts) - 15} more rules_ | |")
    lines.append("")
    lines.append("<details><summary>First entries</summary>\n")
    lines.append("```")
    for e in entries[:limit]:
        lines.append(f"{e['path']}:{e['line']}: [{e['rule']}] {e['message']}")
    if len(entries) > limit:
        lines.append(f"... and {len(entries) - limit} more")
    lines.append("```")
    lines.append("</details>\n")
    return "\n".join(lines)


def _tool_report(
    tool_name: str,
    base: list[dict],
    head: list[dict],
    base_available: bool,
    *,
    line_map: LineMap | None = None,
    base_tokens: LineTokens | None = None,
    head_tokens: LineTokens | None = None,
) -> tuple[str, list[dict]]:
    new, fixed, unchanged = _diff(
        base, head, line_map=line_map, base_tokens=base_tokens, head_tokens=head_tokens
    )
    delta = len(head) - len(base)
    delta_str = f"+{delta}" if delta > 0 else str(delta)
    emoji = "🆕" if delta > 0 else ("✅" if delta < 0 else "➖")

    lines = [f"## {tool_name}\n"]
    if not base_available:
        lines.append(
            "_Base report unavailable (likely main has no config for this tool yet); "
            "treating all head diagnostics as new._\n"
        )
    lines.append(
        f"**Total:** {len(head)} on HEAD, {len(base)} on base "
        f"({emoji} {delta_str})\n"
    )
    lines.append(_section("🆕 New issues", new))
    lines.append(_section("✅ Fixed issues", fixed))
    lines.append(
        f"**Unchanged:** {len(unchanged)} pre-existing issues carried over.\n"
    )
    return "\n".join(lines), new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ruff", type=Path, required=True)
    ap.add_argument("--head-ruff", type=Path, required=True)
    ap.add_argument("--base-ty", type=Path, required=True)
    ap.add_argument("--head-ty", type=Path, required=True)
    ap.add_argument("--base-ref", default="base")
    ap.add_argument("--head-ref", default="HEAD")
    ap.add_argument("--note", default="", help="Optional mode note included in the summary")
    ap.add_argument(
        "--rename-map", type=Path, default=None,
        help="Optional JSON mapping old POSIX paths to new POSIX paths for git mv carry-over",
    )
    ap.add_argument(
        "--line-map", type=Path, default=None,
        help="Optional JSON mapping head POSIX paths to -U0 diff hunks for location-aware matching",
    )
    ap.add_argument(
        "--line-tokens", type=Path, default=None,
        help="Optional JSON with normalized source line tokens for cross-hunk/cross-file move pairing",
    )
    ap.add_argument(
        "--fail-on-new-ty", action="store_true",
        help="Exit 1 when new blocking ty errors are introduced compared to base",
    )
    ap.add_argument(
        "--ty-ignore-rule", action="append", default=[],
        help="ty rule name kept advisory under --fail-on-new-ty (repeatable)",
    )
    ap.add_argument(
        "--ty-exclude-prefix", action="append", default=[],
        help="POSIX path prefix kept advisory under --fail-on-new-ty (repeatable)",
    )
    ap.add_argument(
        "--output", type=Path, help="Write summary to this file instead of stdout"
    )
    args = ap.parse_args(argv)

    renames = _load_rename_map(args.rename_map)
    line_map = _load_line_map(args.line_map)
    base_tokens, head_tokens = _load_line_tokens(args.line_tokens)
    base_ruff = _apply_renames(_normalize_ruff(_load_json(args.base_ruff)), renames)
    head_ruff = _normalize_ruff(_load_json(args.head_ruff))
    raw_base_ty = _normalize_ty(_load_json(args.base_ty))
    base_ty = _apply_renames(raw_base_ty, renames)
    head_ty = _normalize_ty(_load_json(args.head_ty))

    base_ruff_avail = args.base_ruff.exists() and args.base_ruff.stat().st_size > 0
    base_ty_avail = args.base_ty.exists() and args.base_ty.stat().st_size > 0

    ruff_md, _ = _tool_report(
        "ruff", base_ruff, head_ruff, base_ruff_avail,
        line_map=line_map, base_tokens=base_tokens, head_tokens=head_tokens,
    )
    ty_md, _ = _tool_report(
        "ty (type checker)", base_ty, head_ty, base_ty_avail,
        line_map=line_map, base_tokens=base_tokens, head_tokens=head_tokens,
    )

    ignore_rules = frozenset(args.ty_ignore_rule)
    exclude_prefixes = tuple(p.replace("\\", "/").strip("/") for p in args.ty_exclude_prefix if p.strip("/"))
    if args.fail_on_new_ty:
        # Filter both sides BEFORE subtracting, classifying base diagnostics by their original
        # path before rename mappings so warnings or tests/ diagnostics can never grandfather
        # blocking production errors.
        blocking_base = _apply_renames(
            [e for e in raw_base_ty if _is_blocking_ty(e, ignore_rules, exclude_prefixes)],
            renames,
        )
        blocking_head = [e for e in head_ty if _is_blocking_ty(e, ignore_rules, exclude_prefixes)]
        blocking_ty, _, _ = _diff(
            blocking_base, blocking_head,
            line_map=line_map, base_tokens=base_tokens, head_tokens=head_tokens,
        )
    else:
        blocking_ty = []

    buf: list[str] = [f"# 🔎 Lint report: `{args.head_ref}` vs `{args.base_ref}`\n"]
    if args.note:
        buf.append(f"_{args.note}_\n")
    if args.fail_on_new_ty and not base_ty_avail:
        buf.append("_ty gate unavailable: base ty report missing or empty._\n")
    elif blocking_ty:
        buf.append(_section("❌ Blocking ty regressions", blocking_ty, limit=50))
    buf.append(ruff_md)
    buf.append(ty_md)
    if args.fail_on_new_ty:
        if not base_ty_avail:
            buf.append("_ty gate failed closed because the base ty report was unavailable._\n")
        elif blocking_ty:
            buf.append(
                f"_ty gate failed: {len(blocking_ty)} new blocking type error(s) in first-party/stdlib typing "
                "(isolated analysis env does not typecheck third-party SDK imports). "
                "Fix them or suppress a verified false positive with `# ty: ignore[<rule>]`._\n"
            )
        else:
            buf.append(
                "_ty gate passed: 0 new blocking type errors in first-party/stdlib typing "
                "(pre-existing errors grandfathered; isolated analysis env does not typecheck third-party SDK imports)._\n"
            )
    else:
        buf.append("_Diagnostics are surfaced as warnings — this check never fails the build._\n")

    summary = "\n".join(buf)
    if args.output:
        args.output.write_text(summary, encoding="utf-8")
    else:
        print(summary)

    if args.fail_on_new_ty:
        if not base_ty_avail:
            print("ty gate failed closed: base ty report unavailable", file=sys.stderr)
            return 2
        if blocking_ty:
            _emit_blocking_ty_errors(blocking_ty)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
