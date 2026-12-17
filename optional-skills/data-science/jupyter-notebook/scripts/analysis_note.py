#!/usr/bin/env python3
"""Compute a chart from a CSV and state how its numbers were made.

Reads the CSV, hashes its exact bytes, drops rows with missing values (counted
per column), aggregates, and prints a Hermes Desktop ```chart fence body whose
`notes` and `provenance` come from this execution, never from a guess. A local
run receipt records the input hash, options and derived counts (no code, no
cell values, not even x labels) so the same command can be re-checked later with --verify.

Standard library only. Exit codes: 0 ok, 2 bad input/options, 3 stale on
--verify.
"""

from __future__ import annotations

import argparse
import codecs
import csv
import dataclasses
import datetime as dt
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Literal, Optional, get_args

TOOL = "analysis_note/1"
# Limits mirror apps/desktop/src/components/assistant-ui/embeds/chart-spec.ts:
# past any of them the fence would render as source, so refuse instead.
MAX_SERIES = 7
MAX_POINTS = 500
MAX_NOTE_CHARS = 500
MAX_SOURCE_CHARS = 64 * 1024
MAX_MAGNITUDE = 1e15
Aggregation = Literal["none", "sum", "mean", "count", "min", "max"]
ChartType = Literal["bar", "line", "area", "scatter"]
XKind = Literal["category", "date"]
AGGREGATIONS = get_args(Aggregation)
CHART_TYPES = get_args(ChartType)


class AnalysisError(Exception):
    """Input or options cannot produce an honest chart."""


def _utf16_len(text: str) -> int:
    """Length as JavaScript's String.length counts it (what Desktop measures)."""
    return len(text.encode("utf-16-le")) // 2


def _str_list(value, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise AnalysisError(f"{name} must be a list of strings")
    return tuple(value)


def _optional_str(value, name: str) -> Optional[str]:
    if value is not None and not isinstance(value, str):
        raise AnalysisError(f"{name} must be a string")
    return value


def _choice(value, allowed: tuple, name: str):
    if value not in allowed:
        raise AnalysisError(f"{name} must be one of {', '.join(map(str, allowed))}, got {value!r}")
    return value


@dataclasses.dataclass(frozen=True)
class Options:
    """Checked analysis options; the same constructor reads CLI flags and receipts."""

    x: str
    y: tuple[str, ...]
    agg: Aggregation
    type: ChartType
    title: str
    rows: Optional[str]
    na: tuple[str, ...]
    x_kind: Optional[XKind]
    units: tuple[tuple[str, str], ...]
    encoding: str

    @classmethod
    def from_params(cls, params) -> Options:
        if not isinstance(params, dict):
            raise AnalysisError("params must be an object")
        fields = {f.name for f in dataclasses.fields(cls)}
        if set(params) != fields:
            raise AnalysisError(f"params must have exactly the keys {sorted(fields)}")
        x, title, encoding = (_optional_str(params[k], k) for k in ("x", "title", "encoding"))
        y, na = _str_list(params["y"], "y"), _str_list(params["na"], "na")
        if not x or not y or title is None or encoding is None:
            raise AnalysisError("--x and at least one --y are required")
        if len(set(y)) != len(y):
            raise AnalysisError("--y columns must be distinct")
        if len(y) > MAX_SERIES:
            raise AnalysisError(f"{len(y)} --y columns exceeds the chart limit of {MAX_SERIES} series")
        if not na:
            raise AnalysisError("na needs at least one missing-value token")
        units = params["units"]
        if not isinstance(units, dict) or not all(
                k in y and isinstance(v, str) for k, v in units.items()):
            raise AnalysisError("units must map --y columns to strings")
        try:
            codecs.lookup(encoding)
        except LookupError:
            raise AnalysisError(f"unknown encoding {encoding!r}") from None
        return cls(x=x, y=y, agg=_choice(params["agg"], AGGREGATIONS, "agg"),
                   type=_choice(params["type"], CHART_TYPES, "type"), title=title,
                   rows=_optional_str(params["rows"], "rows"), na=na,
                   x_kind=_choice(params["x_kind"], (None, *get_args(XKind)), "x_kind"),
                   units=tuple(sorted(units.items())), encoding=encoding)

    def params(self) -> dict:
        """JSON form stored in the receipt and hashed into the run ID."""
        return {"x": self.x, "y": list(self.y), "agg": self.agg, "type": self.type,
                "title": self.title, "rows": self.rows, "na": list(self.na),
                "x_kind": self.x_kind, "units": dict(self.units), "encoding": self.encoding}

    def unit(self, col: str) -> str:
        return dict(self.units).get(col, "")


def _parse_rows(spec: str | None, total: int) -> tuple[int, int]:
    if not spec:
        return 1, total
    start_s, sep, end_s = spec.partition(":")
    try:
        start = int(start_s) if start_s else 1
        end = int(end_s) if sep and end_s else (total if sep else start)
    except ValueError:
        raise AnalysisError(f"--rows must look like START:END, got {spec!r}") from None
    if start < 1 or end < start or end > total:
        raise AnalysisError(f"--rows {spec} is outside data rows 1-{total}")
    return start, end


def _number(text: str) -> float | None:
    """Strict: plain decimal/exponent text only; no separators or units guessed."""
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
        return None
    return value


def _iso_date(text: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def _units(pairs: list[str]) -> dict[str, str]:
    units: dict[str, str] = {}
    for pair in pairs:
        col, sep, unit = pair.partition("=")
        if not sep or col in units:
            raise AnalysisError(f"--unit expects one COLUMN=UNIT per --y column, got {pair!r}")
        units[col] = unit
    return units


def _read(path: Path, opts: Options) -> tuple[bytes, list[str], list[list[str]]]:
    raw = path.read_bytes()
    try:
        text = raw.decode(opts.encoding)
    except UnicodeDecodeError as exc:
        raise AnalysisError(f"cannot decode {path.name} as {opts.encoding}: {exc}") from None
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise AnalysisError(f"{path.name} is empty")
    header, data = rows[0], rows[1:]
    for col in [opts.x, *opts.y]:
        if col not in header:
            raise AnalysisError(f"column {col!r} not in header {header}")
        if header.count(col) > 1:
            raise AnalysisError(f"column {col!r} appears {header.count(col)} times in the header; "
                                "rename the duplicates so the chart reads one column")
    return raw, header, data


def _clean(header, data, opts: Options):
    """Select the range and drop rows with a missing or non-numeric value."""
    start, end = _parse_rows(opts.rows, len(data))
    na = set(opts.na)
    cols = [opts.x, *opts.y]
    idx = [header.index(c) for c in cols]
    numeric_cols = [opts.type == "scatter"] + [opts.agg != "count"] * len(opts.y)
    counts = {"missing": {c: 0 for c in cols}, "non_numeric": {c: 0 for c in cols}}
    kept = []
    for row in data[start - 1:end]:
        cells = [row[i].strip() if i < len(row) else "" for i in idx]
        drop = False
        for col, cell, numeric in zip(cols, cells, numeric_cols):
            if cell in na:
                counts["missing"][col] += 1
                drop = True
            elif numeric and _number(cell) is None:
                counts["non_numeric"][col] += 1
                drop = True
        if not drop:
            kept.append(cells)
    return (start, end), counts, kept


def _x_order(labels: list[str], opts: Options, warnings: list[str]) -> list[str]:
    parsed = {x: _iso_date(x) for x in labels}
    dates = [d for d in parsed.values() if d is not None]
    if opts.x_kind == "date":
        bad = [x for x, d in parsed.items() if d is None]
        if bad:
            raise AnalysisError(f"--x-kind date: {len(bad)} x value(s) are not ISO dates, e.g. {bad[0]!r}")
        return sorted(labels, key=lambda x: str(parsed[x]))
    if (opts.type in ("line", "area") and len(labels) > 1 and len(dates) == len(labels)
            and dates != sorted(dates)):
        message = "x values look like dates but are not in date order"
        if opts.x_kind is None:
            raise AnalysisError(message + "; pass --x-kind date to order the axis by date, "
                                "or --x-kind category to keep file order")
        warnings.append(message + "; kept in file order (--x-kind category)")
    return labels


def _aggregate(kept, opts: Options, warnings):
    agg = opts.agg
    groups: dict[str, list[list[str]]] = {}
    for cells in kept:
        groups.setdefault(cells[0], []).append(cells[1:])
    if agg == "none":
        dupes = [x for x, rows in groups.items() if len(rows) > 1]
        if dupes:
            raise AnalysisError(f"--agg none but x {dupes[0]!r} has {len(groups[dupes[0]])} rows; "
                                "choose an aggregation")
    x = _x_order(list(groups), opts, warnings)
    fn = {"none": lambda v: v[0], "sum": math.fsum, "mean": lambda v: math.fsum(v) / len(v),
          "min": min, "max": max}
    series = []
    for i, col in enumerate(opts.y):
        if agg == "count":
            values = [float(len(groups[k])) for k in x]
        else:
            values = [fn[agg]([float(r[i]) for r in groups[k]]) for k in x]
        series.append({"name": col, "unit": _note(opts.unit(col), f"unit of {col}"),
                       "values": [_tidy(v) for v in values]})
    # Counts only, in axis order: x labels are cell values and stay out of receipts.
    return x, series, [len(groups[k]) for k in x]


def _tidy(value: float):
    """Exact value; whole numbers print without '.0' (same number, shorter text)."""
    if abs(value) > MAX_MAGNITUDE:
        raise AnalysisError(f"result {value} exceeds the chart's magnitude limit")
    return int(value) if value.is_integer() else value


def _scatter(kept, opts: Options):
    return [{"name": col, "unit": _note(opts.unit(col), f"unit of {col}"),
             "points": [[_tidy(float(c[0])), _tidy(float(c[i + 1]))] for c in kept]}
            for i, col in enumerate(opts.y)]


def _note(text: str, field: str = "note") -> str:
    """Desktop caps notes, units and provenance at 500 UTF-16 units each."""
    if _utf16_len(text) > MAX_NOTE_CHARS:
        raise AnalysisError(f"{field} longer than {MAX_NOTE_CHARS} UTF-16 units: {text[:60]}...")
    return text


def _missing_note(counts, dropped: int, opts: Options) -> str:
    """Total rows dropped, then cells per column (a row can count in several)."""
    parts = []
    for col in counts["missing"]:
        cells = [f"{n} {kind}" for kind, n in (("missing", counts["missing"][col]),
                                               ("non-numeric", counts["non_numeric"][col])) if n]
        if cells:
            parts.append(f"{col}: {', '.join(cells)}")
    tokens = ", ".join(repr(t) for t in opts.na)
    detail = f" ({'; '.join(parts)})" if parts else ""
    rows = "row" if dropped == 1 else "rows"
    return _note(f"dropped {dropped} {rows} with a missing ({tokens}) or non-numeric value{detail}")


def _chart(path: Path, opts: Options, kept, data_rows: int, span, counts, sha: str, run_id: str):
    start, end = span
    in_range = end - start + 1
    warnings: list[str] = []
    agg_label = "none (one row per point)" if opts.agg == "none" else (
        f"{opts.agg} of rows per {opts.x}" if opts.agg == "count"
        else f"{opts.agg} of {', '.join(opts.y)} per {opts.x}")
    chart: dict = {"type": opts.type, "title": opts.title}
    if opts.type == "scatter":
        if opts.agg != "none":
            raise AnalysisError("scatter charts plot rows; use --agg none")
        chart["series"] = _scatter(kept, opts)
        per_x = None
        npoints = len(kept)
    else:
        x, series, per_x = _aggregate(kept, opts, warnings)
        chart["x"], chart["series"] = x, series
        npoints = len(x)
    if npoints > MAX_POINTS:
        raise AnalysisError(f"{npoints} points exceeds the chart limit of {MAX_POINTS}; "
                            "filter or aggregate first")
    range_text = f"data rows {start}-{end} of {data_rows}"
    chart["notes"] = {
        "source": _note(f"{path.name}, columns {opts.x} and {', '.join(opts.y)}"),
        "aggregation": _note(agg_label),
        "filters": _note(range_text if (start, end) != (1, data_rows) else f"none ({range_text})"),
        "missing": _missing_note(counts, in_range - len(kept), opts),
        "denominator": _note(f"{len(kept)} of {in_range} rows in range plotted"),
    }
    chart["provenance"] = {"file": _note(path.name, "file name"), "sha256": sha,
                           "range": _note(range_text), "run": run_id}
    return {k: v for k, v in chart.items() if v != ""}, per_x, warnings


def render(chart: dict) -> str:
    """The exact fence body printed; Desktop refuses bodies over 64 KiB UTF-16 units."""
    body = json.dumps(chart, indent=2, sort_keys=True, ensure_ascii=False)
    size = _utf16_len(body)
    if size > MAX_SOURCE_CHARS:
        raise AnalysisError(f"chart body is {size} UTF-16 units, over Desktop's {MAX_SOURCE_CHARS} "
                            "limit (it would show as JSON, not a chart); filter, aggregate or "
                            "use fewer series")
    return body


def run(path: Path, opts: Options) -> tuple[str, dict]:
    raw, header, data = _read(path, opts)
    sha = hashlib.sha256(raw).hexdigest()
    span, counts, kept = _clean(header, data, opts)
    in_range = span[1] - span[0] + 1
    if not kept:
        raise AnalysisError(f"all {in_range} rows in range were dropped; nothing to chart")
    params = opts.params()
    run_id = "run-" + hashlib.sha256(
        json.dumps({"tool": TOOL, "sha256": sha, "params": params}, sort_keys=True).encode()
    ).hexdigest()[:16]
    chart, per_x, warnings = _chart(path, opts, kept, len(data), span, counts, sha, run_id)
    body = render(chart)
    receipt = {
        "tool": TOOL,
        "run": run_id,
        "input": {"file": path.name, "sha256": sha, "bytes": len(raw), "data_rows": len(data)},
        "params": params,
        "counts": {"rows_in_range": in_range, "rows_plotted": len(kept),
                   "dropped_missing": counts["missing"], "dropped_non_numeric": counts["non_numeric"],
                   "rows_per_point": per_x},
        "warnings": warnings,
        "output_sha256": hashlib.sha256(body.encode()).hexdigest(),
    }
    return body, receipt


def _opts_from_args(args) -> Options:
    return Options.from_params({
        "x": args.x, "y": args.y, "agg": args.agg, "type": args.type, "title": args.title,
        "rows": args.rows, "na": args.na if args.na is not None else [""],
        "x_kind": args.x_kind, "units": _units(args.unit), "encoding": args.encoding})


def _load_receipt(receipt_path: Path) -> tuple[str, str, Options]:
    try:
        old = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
        run_id, sha = old["run"], old["input"]["sha256"]
        if not (isinstance(run_id, str) and isinstance(sha, str)):
            raise TypeError("run and input.sha256 must be strings")
        return run_id, sha, Options.from_params(old["params"])
    except (ValueError, KeyError, TypeError, AnalysisError) as exc:
        raise AnalysisError(f"receipt {receipt_path.name} is not a valid analysis_note receipt: "
                            f"{exc}") from None


def _verify(path: Path, receipt_path: Path) -> int:
    run_id, recorded, opts = _load_receipt(receipt_path)
    old = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    current = hashlib.sha256(path.read_bytes()).hexdigest()
    if current != recorded:
        print(json.dumps({"status": "stale", "run": run_id, "reason": "input changed since the run",
                          "recorded_sha256": recorded, "current_sha256": current}))
        return 3
    _, fresh = run(path, opts)
    status = "current" if fresh == old else "stale"
    print(json.dumps({"status": status, "run": run_id,
                      **({} if status == "current" else {"reason": "rerun differs from receipt"})}))
    return 0 if status == "current" else 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", type=Path)
    p.add_argument("--x", help="category (or numeric, for scatter) column")
    p.add_argument("--y", action="append", default=[], help="value column; repeat for more series")
    p.add_argument("--agg", choices=AGGREGATIONS, default="none")
    p.add_argument("--type", choices=CHART_TYPES, default="bar")
    p.add_argument("--title", default="")
    p.add_argument("--rows", help="1-based data-row range START:END (header excluded)")
    p.add_argument("--na", action="append", help="token that means missing (default: empty cell); repeatable")
    p.add_argument("--x-kind", choices=("category", "date"),
                   help="date: order the axis by ISO date; category: keep file order. "
                        "Unset refuses a line/area axis of out-of-order dates")
    p.add_argument("--unit", action="append", default=[], help="COLUMN=UNIT as stated by the user/data dictionary")
    p.add_argument("--encoding", default="utf-8-sig")
    p.add_argument("--receipt", type=Path, help="receipt path (default ./analysis-runs/<run>.json)")
    p.add_argument("--fence", action="store_true", help="wrap output in a ```chart fence")
    p.add_argument("--verify", type=Path, metavar="RECEIPT", help="re-check a receipt against the CSV")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.verify:
            return _verify(args.csv, args.verify)
        body, receipt = run(args.csv, _opts_from_args(args))
    except (AnalysisError, OSError) as exc:
        print(f"analysis_note: {exc}", file=sys.stderr)
        return 2
    target = args.receipt or Path("analysis-runs") / f"{receipt['run']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for warning in receipt["warnings"]:
        print(f"analysis_note: warning: {warning}", file=sys.stderr)
    print(f"analysis_note: receipt {target}", file=sys.stderr)
    print(f"```chart\n{body}\n```" if args.fence else body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
