#!/usr/bin/env python3
"""Reconcile selected tasks with a budget workbook and draft a cited status.

Joins tasks to workbook rows by exact project ID (never by name), computes
planned-vs-actual variance, and writes every figure with the sheet cell it
came from plus the as-of date the user gave. A blank, non-numeric or
uncalculated actual (``NaN``/``Infinity`` too) stays ``unknown``; nothing is
guessed or defaulted to 0. Figures keep the cell's precision (at least two
decimals, never rounded away).

The script runs offline: it opens no sockets and calls no model. The
``status_draft`` it prints is built only from the cited cells, so the
paragraph cannot drift from the numbers.

Usage:
  project_status.py --workbook budget.xlsx --sheet Budget --tasks tasks.json \\
      --as-of 2026-12-11 [--id-col "Project ID"] [--name-col Project] \\
      [--planned-col Planned] [--actual-col Actual] \\
      [--private-only --route-base-url http://127.0.0.1:11434/v1]

``--workbook`` takes ``.xlsx`` (needs openpyxl) or ``.csv`` (stdlib only).
``--tasks`` is a JSON list of objects; each selected task needs a
``project_id`` (``title`` and ``status`` are optional). Tasks whose
``status`` is ``done``/``completed``/``closed`` are not counted as open.

Exit codes: 0 ok, 2 bad input, 3 private-only work without a verified local
model route (stop and tell the user).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

DONE_STATES = frozenset({"done", "completed", "complete", "closed", "cancelled", "canceled"})
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


class InputError(Exception):
    """Bad input the user must fix; printed as JSON with exit 2."""


@dataclass(frozen=True)
class Cell:
    ref: str            # e.g. "Budget!D4"
    raw: object         # value as stored (None = blank)
    formula: bool = False  # formula cell with no cached result


def _col_letter(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def is_local_route(base_url: str) -> bool:
    """True only for a model endpoint on this machine or a private network."""
    try:
        host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or addr.is_private or addr.is_link_local or (
        addr.version == 4 and addr in _CGNAT)


def _read_csv(path: Path, sheet: str) -> list[list[Cell]]:
    label = sheet or path.name
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    return [[Cell(f"{label}!{_col_letter(c)}{r + 1}", v if v.strip() else None)
             for c, v in enumerate(row)] for r, row in enumerate(rows)]


def _read_xlsx(path: Path, sheet: str) -> tuple[str, list[list[Cell]]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # documented prerequisite, reported not raised
        raise InputError("openpyxl is not installed; use the documents environment "
                         "(see the microsoft-office skill) or export the sheet to CSV") from exc
    values = load_workbook(path, data_only=True)  # cached results, as last saved
    formulas = load_workbook(path, data_only=False)
    name = sheet or values.sheetnames[0]
    if name not in values.sheetnames:
        raise InputError(f"sheet {name!r} not found; sheets: {values.sheetnames}")
    out = []
    for vrow, frow in zip(values[name].iter_rows(), formulas[name].iter_rows()):
        row = []
        for vcell, fcell in zip(vrow, frow):
            is_formula = isinstance(fcell.value, str) and fcell.value.startswith("=")
            row.append(Cell(f"{name}!{vcell.coordinate}", vcell.value,
                            formula=is_formula and vcell.value is None))
        out.append(row)
    return name, out


def _number(cell: Cell | None) -> tuple[Decimal | None, str]:
    """(value, reason); value None means unknown and reason says why."""
    if cell is not None and cell.formula:
        return None, "formula has no calculated value (open and save the file, or run xlsx_recalc.py)"
    if cell is None or cell.raw is None:
        return None, "blank"
    raw = cell.raw
    if isinstance(raw, bool):
        return None, "not a number"
    if isinstance(raw, float):
        # Excel keeps 15 significant digits; repr noise (0.30000000000000004) is not data.
        value = Decimal(format(raw, ".15g"))
    elif isinstance(raw, (int, Decimal)):
        value = Decimal(raw)
    else:
        text = str(raw).strip().replace(",", "").replace("$", "").replace("€", "").replace("£", "")
        if text.startswith("(") and text.endswith(")"):
            text = "-" + text[1:-1]
        try:
            value = Decimal(text)
        except InvalidOperation:
            return None, f"not a number ({str(raw)[:40]!r})"
    if not value.is_finite():
        return None, f"not a finite number ({str(raw)[:40]!r})"
    return value, ""


def _money(value: Decimal) -> str:
    """Two decimals, or the source's own precision when it has more."""
    exponent = value.as_tuple().exponent
    shown = value if isinstance(exponent, int) and exponent < -2 else value.quantize(Decimal("0.01"))
    return f"{shown:,}"


def _find_col(header: list[Cell], wanted: str) -> int | None:
    names = [str(c.raw).strip().casefold() if c.raw is not None else "" for c in header]
    key = wanted.strip().casefold()
    return names.index(key) if key in names else None


def _require_col(header: list[Cell], wanted: str) -> int:
    index = _find_col(header, wanted)
    if index is None:
        raise InputError(f"column {wanted!r} not in header row: "
                         f"{[c.raw for c in header if c.raw is not None]}")
    return index


def _project_rows(rows: list[list[Cell]], args) -> tuple[dict, list[str]]:
    if not rows:
        raise InputError("workbook sheet is empty")
    header = rows[0]
    id_i = _require_col(header, args.id_col)
    name_i = _find_col(header, args.name_col)
    plan_i = _require_col(header, args.planned_col)
    act_i = _require_col(header, args.actual_col)
    by_id: dict[str, list[list[Cell]]] = {}
    for row in rows[1:]:
        cell = row[id_i] if id_i < len(row) else None
        if cell is None or cell.raw is None:
            continue
        by_id.setdefault(str(cell.raw).strip(), []).append(row)
    duplicates = sorted(k for k, v in by_id.items() if len(v) > 1)

    def pick(row, i):
        return row[i] if i is not None and i < len(row) else None

    projects = {pid: {"name": pick(r[0], name_i), "planned": pick(r[0], plan_i),
                      "actual": pick(r[0], act_i)}
                for pid, r in by_id.items() if len(r) == 1}
    return projects, duplicates


def _figure(cell: Cell | None) -> dict:
    value, reason = _number(cell)
    fig = {"cell": cell.ref if cell else None,
           "value": None if value is None else float(value),
           "state": "known" if value is not None else "unknown"}
    if value is None:
        fig["reason"] = reason
    return fig


def _summarise(pid: str, row: dict, tasks: list[dict], as_of: str) -> tuple[dict, str]:
    planned, _ = _number(row["planned"])
    actual, actual_reason = _number(row["actual"])
    name = row["name"].raw if row["name"] is not None and row["name"].raw is not None else ""
    open_tasks = [t for t in tasks if str(t.get("status", "")).strip().casefold() not in DONE_STATES]
    entry = {"project_id": pid, "name": name, "planned": _figure(row["planned"]),
             "actual": _figure(row["actual"]), "variance": None, "variance_pct": None,
             "over_budget": None, "open_tasks": [t.get("title") or t.get("id") for t in open_tasks],
             "selected_tasks": len(tasks)}
    label = f"{pid} {name}".strip()
    act_ref = entry["actual"]["cell"] or "no actual cell"
    plan_ref = entry["planned"]["cell"] or "no planned cell"
    if planned is None or actual is None:
        missing = "actual" if actual is None else "planned"
        why = actual_reason if actual is None else entry["planned"].get("reason", "")
        cell_ref = act_ref if actual is None else plan_ref
        text = (f"{label}: {missing} spend unknown ({cell_ref} {why}); variance not "
                f"calculated as of {as_of}")
    else:
        variance = actual - planned
        entry["variance"] = float(variance)
        entry["over_budget"] = variance > 0
        if planned != 0:
            entry["variance_pct"] = float((variance / planned * 100).quantize(Decimal("0.1")))
        direction = "over" if variance > 0 else "under" if variance < 0 else "on"
        delta = "" if variance == 0 else f"{_money(abs(variance))} "
        pct = f" ({abs(entry['variance_pct'])}%)" if entry["variance_pct"] not in (None, 0) else ""
        text = (f"{label}: actual {_money(actual)} vs planned {_money(planned)} "
                f"({act_ref}, {plan_ref}), {delta}{direction} budget{pct} as of {as_of}")
    text += f"; {len(open_tasks)} open of {len(tasks)} selected task(s)."
    return entry, text


def reconcile(args) -> dict:
    path = Path(args.workbook)
    if not path.is_file():
        raise InputError(f"workbook not found: {path}")
    try:
        tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read tasks JSON: {exc}") from exc
    if not isinstance(tasks, list):
        raise InputError("tasks JSON must be a list of task objects")
    if path.suffix.lower() == ".csv":
        sheet, rows = args.sheet or path.name, _read_csv(path, args.sheet)
    elif path.suffix.lower() in {".xlsx", ".xlsm"}:
        sheet, rows = _read_xlsx(path, args.sheet)
    else:
        raise InputError("workbook must be .xlsx, .xlsm or .csv")
    projects, duplicates = _project_rows(rows, args)

    grouped: dict[str, list[dict]] = {}
    unmatched = []
    for task in tasks:
        pid = str(task.get("project_id") or "").strip() if isinstance(task, dict) else ""
        if pid and pid in projects:
            grouped.setdefault(pid, []).append(task)
        else:
            reason = ("no project_id" if not pid else
                      "project_id appears on more than one row" if pid in duplicates else
                      "project_id not in workbook")
            unmatched.append({"task": task, "reason": reason})

    entries, lines = [], []
    for pid in sorted(grouped):
        entry, text = _summarise(pid, projects[pid], grouped[pid], args.as_of)
        entries.append(entry)
        lines.append(text)
    if unmatched:
        lines.append(f"{len(unmatched)} selected task(s) did not match a workbook project ID "
                     "and are excluded from the figures.")
    return {
        "as_of": args.as_of,
        "source": {"path": str(path), "sheet": sheet,
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "projects": entries,
        "unmatched_tasks": unmatched,
        "duplicate_project_ids": duplicates,
        "status_draft": " ".join(lines),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workbook", required=True)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--as-of", required=True, help="date the workbook figures describe (YYYY-MM-DD)")
    ap.add_argument("--id-col", default="Project ID")
    ap.add_argument("--name-col", default="Project")
    ap.add_argument("--planned-col", default="Planned")
    ap.add_argument("--actual-col", default="Actual")
    ap.add_argument("--private-only", action="store_true",
                    help="refuse unless --route-base-url is a verified local model endpoint")
    ap.add_argument("--route-base-url", default="",
                    help="base URL of the model route this session uses (from `hermes config get model.base_url`)")
    args = ap.parse_args(argv)
    if args.private_only and not is_local_route(args.route_base_url):
        print(json.dumps({"error": "stop: private-only work needs a verified local model route",
                          "route_base_url": args.route_base_url or None}))
        return 3
    try:
        result = reconcile(args)
    except InputError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
