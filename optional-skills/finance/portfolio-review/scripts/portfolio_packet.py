#!/usr/bin/env python3
"""Build and verify a private, offline portfolio review packet.

``build`` reads three user-supplied files: a holdings CSV, an offline prices
CSV and a policy JSON (target weights, tolerance bands, the asset class of
each known symbol, the snapshot date, the maximum price age and the hosts
approved to hold the data). It computes one snapshot, then writes a workbook
and a deck that are both rendered from that snapshot only:

    <out>/snapshot.json   every number, with a content hash (snapshot_id)
    <out>/review.xlsx     Snapshot, Allocation (+ chart), Holdings, Excluded
    <out>/review.pptx     title, allocation table + chart, excluded holdings

``verify`` reopens the two files and reconciles every total, weight, chart
value and snapshot id against snapshot.json; it exits 1 on any mismatch.

The script is read-only and local-only: it opens no network connection,
recommends nothing and places no trades. It stops (exit 3, nothing written)
when this host is not in the policy's ``approved_hosts`` or when the output
directory sits on a network filesystem or a cloud-synced folder, because
either would move private holdings off the approved host.

Needs openpyxl and python-pptx (the Hermes documents environment:
``hermes pm environment documents --extra documents``).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import socket
import sys
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

EXIT_MISMATCH = 1
EXIT_INPUT = 2
EXIT_HOST = 3

CENT = Decimal("0.01")
BP = Decimal("0.0001")
NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "fuse.rclone", "9p", "davfs", "fuse.s3fs", "afpfs"}
SYNC_DIR_MARKERS = ("dropbox", "onedrive", "google drive", "googledrive", "icloud", "mobile documents", "box sync", "mega")
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
CORE_TIME_RE = re.compile(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*(</dcterms:(?:created|modified)>)")


class InputError(Exception):
    pass


class HostError(Exception):
    pass


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _weight(value: Decimal) -> Decimal:
    return value.quantize(BP, rounding=ROUND_HALF_UP)


def _dec(raw: str, what: str) -> Decimal:
    try:
        value = Decimal(str(raw).strip().replace(",", ""))
    except Exception as exc:  # decimal.InvalidOperation
        raise InputError(f"{what}: not a number: {raw!r}") from exc
    if not value.is_finite():
        raise InputError(f"{what}: not a finite number: {raw!r}")
    return value


def _date(raw: str, what: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(raw).strip())
    except ValueError as exc:
        raise InputError(f"{what}: expected YYYY-MM-DD, got {raw!r}") from exc


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows:
        missing = [c for c in required if c not in rows[0]]
        if missing:
            raise InputError(f"{path.name}: missing column(s) {', '.join(missing)}")
    return rows


# ---------------------------------------------------------------- host guard


def _mount_fstype(path: Path) -> str:
    mounts = Path("/proc/mounts")
    if not mounts.exists():
        return ""
    best, fstype = "", ""
    target = str(path)
    for line in mounts.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        point = parts[1].replace("\\040", " ")
        if (target == point or target.startswith(point.rstrip("/") + "/")) and len(point) >= len(best):
            best, fstype = point, parts[2]
    return fstype


def check_host(policy: dict, out_dir: Path) -> str:
    approved = [str(h).lower() for h in policy.get("approved_hosts") or []]
    host = socket.gethostname().lower()
    if not approved:
        raise HostError("policy has no approved_hosts; name the machine allowed to hold this data")
    if host not in approved:
        raise HostError(f"this host ({host}) is not in the policy's approved_hosts {approved}")
    resolved = out_dir.expanduser().resolve()
    lowered = str(resolved).lower()
    for marker in SYNC_DIR_MARKERS:
        if marker in lowered:
            raise HostError(f"output folder {resolved} looks cloud-synced ({marker}); choose a local folder")
    fstype = _mount_fstype(resolved)
    if fstype in NETWORK_FS:
        raise HostError(f"output folder {resolved} is on a network filesystem ({fstype}); choose a local folder")
    return host


# ------------------------------------------------------------------ snapshot


def compute_snapshot(holdings_csv: Path, prices_csv: Path, policy: dict) -> dict:
    snap_date = _date(policy.get("snapshot_date", ""), "policy.snapshot_date")
    max_age = int(policy.get("max_price_age_days", 3))
    targets = {k: _dec(v, f"target {k}") for k, v in (policy.get("targets") or {}).items()}
    if any(k.startswith(("=", "Snapshot ")) or k == "Total" for k in targets):
        raise InputError("reserved or formula-like asset class name")
    if not targets:
        raise InputError("policy.targets is empty")
    if sum(targets.values()) != Decimal(1):
        raise InputError(f"policy.targets must sum to 1, got {sum(targets.values())}")
    band = _dec(policy.get("band", "0.05"), "policy.band")
    classes = {str(k).upper(): v for k, v in (policy.get("securities") or {}).items()}
    for sym, cls in classes.items():
        if cls not in targets:
            raise InputError(f"policy.securities: {sym} maps to {cls!r}, which has no target")

    prices: dict[str, tuple[Decimal, dt.date]] = {}
    for i, row in enumerate(_read_csv(prices_csv, ("symbol", "price", "as_of")), start=2):
        sym = row["symbol"].strip().upper()
        price = _dec(row["price"], f"prices row {i} price")
        as_of = _date(row["as_of"], f"prices row {i} as_of")
        if sym in prices and prices[sym][1] >= as_of:
            continue
        prices[sym] = (price, as_of)

    included: list[dict] = []
    excluded: list[dict] = []
    for i, row in enumerate(_read_csv(holdings_csv, ("account", "symbol", "quantity")), start=2):
        sym = row["symbol"].strip().upper()
        qty = _dec(row["quantity"], f"holdings row {i} quantity")
        entry = {"account": row["account"].strip(), "symbol": sym, "quantity": str(qty)}
        quote = prices.get(sym)
        if quote:
            entry["price"] = str(quote[0])
            entry["price_date"] = quote[1].isoformat()
            entry["value"] = str(_money(qty * quote[0]))
        else:
            entry["price"] = entry["price_date"] = entry["value"] = None
        if sym not in classes:
            entry["reason"] = "unidentified: symbol has no asset class in the policy"
            excluded.append(entry)
        elif not quote:
            entry["reason"] = "no offline price"
            excluded.append(entry)
        elif quote[1] > snap_date:
            entry["reason"] = f"price dated after the snapshot ({quote[1]})"
            excluded.append(entry)
        elif (snap_date - quote[1]).days > max_age:
            entry["reason"] = f"stale price: {(snap_date - quote[1]).days} days old (limit {max_age})"
            excluded.append(entry)
        else:
            entry["asset_class"] = classes[sym]
            included.append(entry)

    included_total = _money(sum((Decimal(h["value"]) for h in included), Decimal(0)))
    excluded_valued = _money(sum((Decimal(h["value"]) for h in excluded if h["value"]), Decimal(0)))
    allocation = []
    for cls in sorted(targets):
        value = _money(sum((Decimal(h["value"]) for h in included if h["asset_class"] == cls), Decimal(0)))
        weight = _weight(value / included_total) if included_total else Decimal(0)
        deviation = _weight(weight - targets[cls])
        allocation.append(
            {
                "asset_class": cls,
                "value": str(value),
                "weight": str(weight),
                "target": str(_weight(targets[cls])),
                "deviation": str(deviation),
                "outside_band": abs(deviation) > band,
            }
        )

    body = {
        "snapshot_date": snap_date.isoformat(),
        "max_price_age_days": max_age,
        "band": str(band),
        "inputs": {
            "holdings_sha256": hashlib.sha256(holdings_csv.read_bytes()).hexdigest(),
            "prices_sha256": hashlib.sha256(prices_csv.read_bytes()).hexdigest(),
            "policy_sha256": hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        },
        "totals": {
            "included_value": str(included_total),
            "excluded_value_priced": str(excluded_valued),
            "excluded_unpriced_count": sum(1 for h in excluded if not h["value"]),
            "gross_value_priced": str(_money(included_total + excluded_valued)),
        },
        "allocation": allocation,
        "holdings": sorted(included, key=lambda h: (h["account"], h["symbol"])),
        "excluded": sorted(excluded, key=lambda h: (h["account"], h["symbol"])),
    }
    canon = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    body["snapshot_id"] = hashlib.sha256(canon).hexdigest()[:16]
    return body


# ----------------------------------------------------------------- rendering


def _normalize_zip(data: bytes, stamp: str) -> bytes:
    """Rewrite an OOXML zip so equal inputs give equal bytes.

    Entry times are fixed, every ``docProps/core.xml`` created/modified time is
    set to the snapshot date, and embedded workbooks (the deck chart's data
    sheet, which python-pptx stamps with the wall clock) get the same treatment.
    """
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            payload = src.read(info.filename)
            if info.filename.endswith("docProps/core.xml"):
                payload = CORE_TIME_RE.sub(rb"\g<1>" + stamp.encode() + rb"\g<2>", payload)
            elif info.filename.endswith((".xlsx", ".xlsm", ".docx", ".pptx")):
                payload = _normalize_zip(payload, stamp)
            fixed = zipfile.ZipInfo(info.filename, date_time=FIXED_ZIP_TIME)
            fixed.compress_type = zipfile.ZIP_DEFLATED
            fixed.external_attr = 0o600 << 16
            dst.writestr(fixed, payload)
    return out.getvalue()


def _stamp(snap: dict) -> str:
    return f"Snapshot {snap['snapshot_id']} as of {snap['snapshot_date']}"


def write_workbook(snap: dict, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, Reference
    from openpyxl.styles import Font

    stamp_time = dt.datetime.fromisoformat(snap["snapshot_date"])
    wb = Workbook()
    ws = wb.active
    ws.title = "Snapshot"
    rows = [
        ("Snapshot id", snap["snapshot_id"]),
        ("Snapshot date", snap["snapshot_date"]),
        ("Included value", float(snap["totals"]["included_value"])),
        ("Excluded value (priced)", float(snap["totals"]["excluded_value_priced"])),
        ("Excluded holdings without a price", snap["totals"]["excluded_unpriced_count"]),
        ("Gross value (priced)", float(snap["totals"]["gross_value_priced"])),
        ("Max price age (days)", snap["max_price_age_days"]),
        ("Tolerance band", float(snap["band"])),
        ("Note", "Read-only review. No recommendations or trades."),
    ]
    for r in rows:
        ws.append(r)
    ws["A1"].font = Font(bold=True)
    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 50

    al = wb.create_sheet("Allocation")
    al.append(["Asset class", "Value", "Weight", "Target", "Deviation", "Outside band"])
    for a in snap["allocation"]:
        al.append([a["asset_class"], float(a["value"]), float(a["weight"]), float(a["target"]), float(a["deviation"]), "yes" if a["outside_band"] else "no"])
    al.append(["Total", float(snap["totals"]["included_value"]), None, None, None, None])
    al.append([_stamp(snap)])
    for row in al.iter_rows(min_row=2, min_col=3, max_col=5):
        for cell in row:
            cell.number_format = "0.00%"
    n = len(snap["allocation"])
    chart = BarChart()
    chart.title = f"Weight vs target ({snap['snapshot_date']})"
    chart.add_data(Reference(al, min_col=3, max_col=4, min_row=1, max_row=n + 1), titles_from_data=True)
    chart.set_categories(Reference(al, min_col=1, min_row=2, max_row=n + 1))
    al.add_chart(chart, "H2")

    for name, items in (("Holdings", snap["holdings"]), ("Excluded", snap["excluded"])):
        sh = wb.create_sheet(name)
        last = "Asset class" if name == "Holdings" else "Reason"
        sh.append(["Account", "Symbol", "Quantity", "Price", "Price date", "Value", last])
        for h in items:
            sh.append([
                h["account"], h["symbol"], float(h["quantity"]),
                float(h["price"]) if h["price"] else None, h["price_date"],
                float(h["value"]) if h["value"] else None,
                h.get("asset_class") if name == "Holdings" else h["reason"],
            ])
        sh.append([_stamp(snap)])

    for sheet in wb:
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        sheet.page_setup.orientation = "landscape"
        if sheet != ws:
            sheet.freeze_panes = "A2"
            for column, width in zip("ABCDEFG", (24, 16, 14, 14, 16, 16, 54 if sheet != al else 3)):
                sheet.column_dimensions[column].width = width
            for cell in sheet[1]:
                cell.font = Font(bold=True)
        for row in sheet:
            for cell in row:
                if cell.data_type == "f":  # input labels are literal text, never formulas
                    cell.data_type = "s"

    wb.properties.creator = "portfolio-review"
    wb.properties.created = stamp_time
    wb.properties.modified = stamp_time
    buf = io.BytesIO()
    wb.save(buf)
    path.write_bytes(_normalize_zip(buf.getvalue(), snap["snapshot_date"] + "T00:00:00Z"))


def write_deck(snap: dict, path: Path) -> None:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches, Pt

    stamp_time = dt.datetime.fromisoformat(snap["snapshot_date"])
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    def slide(title: str):
        s = prs.slides.add_slide(blank)
        tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12), Inches(0.8))
        tb.name = "Title"
        tb.text_frame.text = title
        tb.text_frame.paragraphs[0].runs[0].font.size = Pt(30)
        foot = s.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(12), Inches(0.4))
        foot.name = "SnapshotStamp"
        foot.text_frame.text = _stamp(snap)
        foot.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
        return s

    t = snap["totals"]
    s = slide("Portfolio review")
    body = s.shapes.add_textbox(Inches(0.5), Inches(1.4), Inches(12), Inches(4))
    body.name = "Summary"
    tf = body.text_frame
    tf.text = f"Included value: {t['included_value']}"
    for line in (
        f"Excluded value (priced): {t['excluded_value_priced']}",
        f"Excluded holdings without a price: {t['excluded_unpriced_count']}",
        f"Gross value (priced): {t['gross_value_priced']}",
        "Read-only review: no recommendations or trades.",
    ):
        tf.add_paragraph().text = line

    s = slide("Allocation vs policy")
    alloc = snap["allocation"]
    tbl = s.shapes.add_table(len(alloc) + 2, 5, Inches(0.4), Inches(1.3), Inches(6.7), Inches(0.4) * (len(alloc) + 2))
    tbl.name = "AllocationTable"
    grid = tbl.table
    for c, head in enumerate(("Asset class", "Value", "Weight", "Target", "Deviation")):
        grid.cell(0, c).text = head
    for r, a in enumerate(alloc, start=1):
        dev = Decimal(a["deviation"]) * 100
        cells = (a["asset_class"], a["value"], f"{Decimal(a['weight']) * 100:.2f}%", f"{Decimal(a['target']) * 100:.2f}%", f"{dev:+.2f} pp" + (" *" if a["outside_band"] else ""))
        for c, text in enumerate(cells):
            grid.cell(r, c).text = text
    grid.cell(len(alloc) + 1, 0).text = "Total"
    grid.cell(len(alloc) + 1, 1).text = t["included_value"]
    for c, width in enumerate((2.0, 1.4, 1.0, 1.0, 1.3)):
        grid.columns[c].width = Inches(width)
    for row in grid.rows:
        for cell in row.cells:
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(13)
    data = CategoryChartData()
    data.categories = [a["asset_class"] for a in alloc]
    data.add_series("Weight", [float(a["weight"]) for a in alloc])
    data.add_series("Target", [float(a["target"]) for a in alloc])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.3), Inches(1.3), Inches(5.6), Inches(5), data)
    gf.name = "AllocationChart"
    gf.chart.has_legend = True

    s = slide("Excluded from allocation")
    ex = snap["excluded"]
    tbl = s.shapes.add_table(len(ex) + 1, 5, Inches(0.5), Inches(1.3), Inches(12.3), Inches(0.4) * (len(ex) + 1))
    tbl.name = "ExcludedTable"
    grid = tbl.table
    for c, head in enumerate(("Account", "Symbol", "Value", "Price date", "Reason")):
        grid.cell(0, c).text = head
    for r, h in enumerate(ex, start=1):
        for c, text in enumerate((h["account"], h["symbol"], h["value"] or "unpriced", h["price_date"] or "-", h["reason"])):
            grid.cell(r, c).text = text

    cp = prs.core_properties
    cp.author = "portfolio-review"
    cp.created = cp.modified = stamp_time
    cp.last_modified_by = "portfolio-review"
    cp.revision = 1
    buf = io.BytesIO()
    prs.save(buf)
    path.write_bytes(_normalize_zip(buf.getvalue(), snap["snapshot_date"] + "T00:00:00Z"))


# -------------------------------------------------------------- reconciliation


def reconcile(out_dir: Path) -> list[str]:
    """Reopen the workbook and the deck and compare them with snapshot.json."""
    from openpyxl import load_workbook

    snap = json.loads((out_dir / "snapshot.json").read_text(encoding="utf-8-sig"))
    stamp = _stamp(snap)
    problems: list[str] = []
    t = snap["totals"]
    if Decimal(t["gross_value_priced"]) != Decimal(t["included_value"]) + Decimal(t["excluded_value_priced"]):
        problems.append("snapshot: gross value is not included + excluded")

    wb = load_workbook(out_dir / "review.xlsx", read_only=False)
    meta = {r[0]: r[1] for r in wb["Snapshot"].iter_rows(values_only=True)}
    if meta.get("Snapshot id") != snap["snapshot_id"] or meta.get("Snapshot date") != snap["snapshot_date"]:
        problems.append("workbook: Snapshot sheet id/date differ from snapshot.json")
    for label, key in (("Included value", "included_value"), ("Excluded value (priced)", "excluded_value_priced"), ("Gross value (priced)", "gross_value_priced")):
        if _money(Decimal(str(meta.get(label)))) != Decimal(t[key]):
            problems.append(f"workbook: {label} {meta.get(label)} != {t[key]}")
    rows = list(wb["Allocation"].iter_rows(min_row=2, values_only=True))
    wb_alloc = {r[0]: r for r in rows if r[0] and r[0] != "Total" and not str(r[0]).startswith("Snapshot ")}
    for a in snap["allocation"]:
        r = wb_alloc.get(a["asset_class"])
        if not r or _money(Decimal(str(r[1]))) != Decimal(a["value"]) or _weight(Decimal(str(r[2]))) != Decimal(a["weight"]):
            problems.append(f"workbook: Allocation row {a['asset_class']} differs")
    for sheet in ("Allocation", "Holdings", "Excluded"):
        if not any(r and r[0] == stamp for r in wb[sheet].iter_rows(values_only=True)):
            problems.append(f"workbook: {sheet} sheet lacks '{stamp}'")
    wb_excluded = sum((Decimal(str(r[5])) for r in wb["Excluded"].iter_rows(min_row=2, values_only=True) if r[1] and r[5] is not None), Decimal(0))
    if _money(wb_excluded) != Decimal(t["excluded_value_priced"]):
        problems.append(f"workbook: Excluded sheet sums to {wb_excluded}, snapshot says {t['excluded_value_priced']}")

    problems.extend(_check_deck(out_dir, snap))
    return problems


def _check_deck(out_dir: Path, snap: dict) -> list[str]:
    from pptx import Presentation

    problems: list[str] = []
    stamp, t = _stamp(snap), snap["totals"]
    required = {"Summary", "AllocationTable", "AllocationChart", "ExcludedTable"}
    prs = Presentation(str(out_dir / "review.pptx"))
    for i, s in enumerate(prs.slides, start=1):
        shapes = {sh.name: sh for sh in s.shapes}
        required.difference_update(shapes)
        if "SnapshotStamp" not in shapes or shapes["SnapshotStamp"].text_frame.text != stamp:
            problems.append(f"deck: slide {i} lacks '{stamp}'")
        if "Summary" in shapes:
            text = shapes["Summary"].text_frame.text
            for key in ("included_value", "excluded_value_priced", "gross_value_priced"):
                if t[key] not in text:
                    problems.append(f"deck: summary slide lacks {key} {t[key]}")
        if "AllocationTable" in shapes:
            grid = shapes["AllocationTable"].table
            n = len(grid.rows)
            deck_rows = {grid.cell(r, 0).text: grid.cell(r, 1).text for r in range(1, n)}
            if deck_rows.get("Total") != t["included_value"]:
                problems.append(f"deck: table total {deck_rows.get('Total')} != workbook {t['included_value']}")
            for a in snap["allocation"]:
                if deck_rows.get(a["asset_class"]) != a["value"]:
                    problems.append(f"deck: table value for {a['asset_class']} differs")
            body_sum = sum((Decimal(v) for k, v in deck_rows.items() if k != "Total"), Decimal(0))
            if _money(body_sum) != Decimal(t["included_value"]):
                problems.append(f"deck: table rows sum to {body_sum}, total says {t['included_value']}")
        if "AllocationChart" in shapes:
            plot = shapes["AllocationChart"].chart.plots[0]
            cats = list(plot.categories)
            series = {se.name: list(se.values) for se in plot.series}
            for a in snap["allocation"]:
                idx = cats.index(a["asset_class"]) if a["asset_class"] in cats else None
                if idx is None or _weight(Decimal(str(series["Weight"][idx]))) != Decimal(a["weight"]) or _weight(Decimal(str(series["Target"][idx]))) != Decimal(a["target"]):
                    problems.append(f"deck: chart point for {a['asset_class']} differs")
        if "ExcludedTable" in shapes:
            grid = shapes["ExcludedTable"].table
            vals = [grid.cell(r, 2).text for r in range(1, len(grid.rows))]
            deck_ex = sum((Decimal(v) for v in vals if v != "unpriced"), Decimal(0))
            if _money(deck_ex) != Decimal(t["excluded_value_priced"]):
                problems.append(f"deck: excluded table sums to {deck_ex}, workbook says {t['excluded_value_priced']}")
            if len(vals) != len(snap["excluded"]):
                problems.append("deck: excluded table row count differs")
    problems.extend(f"deck: missing {name}" for name in sorted(required))
    return problems


# ---------------------------------------------------------------------- CLI


def cmd_build(args: argparse.Namespace) -> int:
    policy = json.loads(Path(args.policy).read_text(encoding="utf-8-sig"))
    out = Path(args.out_dir)
    check_host(policy, out)
    snap = compute_snapshot(Path(args.holdings), Path(args.prices), policy)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshot.json").write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_workbook(snap, out / "review.xlsx")
    write_deck(snap, out / "review.pptx")
    problems = reconcile(out)
    summary = {
        "snapshot_id": snap["snapshot_id"],
        "snapshot_date": snap["snapshot_date"],
        "totals": snap["totals"],
        "allocation": snap["allocation"],
        "excluded": [{k: h[k] for k in ("account", "symbol", "value", "price_date", "reason")} for h in snap["excluded"]],
        "files": {name: str(out / name) for name in ("snapshot.json", "review.xlsx", "review.pptx")},
        "reconciled": not problems,
        "problems": problems,
    }
    print(json.dumps(summary, indent=2))
    return EXIT_MISMATCH if problems else 0


def cmd_verify(args: argparse.Namespace) -> int:
    problems = reconcile(Path(args.out_dir))
    print(json.dumps({"reconciled": not problems, "problems": problems}, indent=2))
    return EXIT_MISMATCH if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="compute the snapshot and write workbook + deck")
    b.add_argument("--holdings", required=True)
    b.add_argument("--prices", required=True)
    b.add_argument("--policy", required=True)
    b.add_argument("--out-dir", required=True)
    b.set_defaults(func=cmd_build)
    v = sub.add_parser("verify", help="reconcile an existing packet against its snapshot")
    v.add_argument("--out-dir", required=True)
    v.set_defaults(func=cmd_verify)
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except HostError as exc:
        print(json.dumps({"stopped": "host", "error": str(exc)}), file=sys.stderr)
        return EXIT_HOST
    except (InputError, OSError, ValueError) as exc:
        print(json.dumps({"stopped": "input", "error": str(exc)}), file=sys.stderr)
        return EXIT_INPUT
    except ImportError as exc:
        print(json.dumps({"stopped": "dependency", "error": f"{exc}; run with the documents environment: hermes pm environment documents --extra documents"}), file=sys.stderr)
        return EXIT_INPUT


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
