#!/usr/bin/env python3
"""Build a client proposal bundle from one approved estimate manifest.

  proposal_bundle.py build manifest.json OUT_DIR [--route-base-url URL]
  proposal_bundle.py check manifest.json FILE [FILE ...]

``build`` writes three files from the manifest and nothing else:
``<id>-scope.docx`` (scope and pricing table), ``<id>-budget.xlsx`` (one
visible sheet) and ``<id>-cover-note.md`` (an unsent draft). Every total is
computed once, here, from quantity x rate, so revising a line and rebuilding
updates all three. Only the client-facing fields listed in ``LINE_FIELDS`` /
``TOP_FIELDS`` are copied out; anything under an ``internal`` key (cost
rates, margins, private notes) or any other key is never read into a client
file. The bundle is built and checked in a private staging directory and
only moved into OUT_DIR when ``check`` finds nothing; a failed build leaves
any earlier bundle in OUT_DIR untouched. Rates keep their approved precision
(at least two decimals); line amounts and the total are rounded to cents.

``check`` scans finished files (a hand-edited workbook too) for: text from
the manifest's internal or unlisted fields, internal-only numbers, hidden or
very-hidden sheets, cell comments/notes, Word comments, and custom document
properties. Text and numbers are matched against the visible text of each
part (Word runs joined, XML attributes such as column widths ignored).

Manifest (JSON):
  {"proposal_id": "P-2026-014", "client": "Example Client Ltd",
   "title": "Website rebuild", "currency": "USD",
   "approved": {"by": "Sam Lee", "on": "2026-12-10"},
   "local_only": false, "valid_until": "2027-01-31", "summary": "...",
   "lines": [{"id": "S-01", "scope": "Discovery workshops", "quantity": 12,
              "unit": "hours", "rate": 150,
              "internal": {"cost_rate": 80, "note": "..."}}],
   "cover": {"to": "Dana", "from": "Sam", "body": "..."},
   "internal": {"margin_pct": 38, "notes": "..."}}

Exit codes: 0 ok, 1 disclosure findings, 2 bad manifest or helper failure,
3 local-only manifest without a verified local model route (stop).
Needs python-docx and openpyxl for ``build`` (the documents interpreter);
``check`` and the route gate are stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
TOP_FIELDS = ("proposal_id", "client", "title", "currency", "approved", "local_only",
              "valid_until", "summary", "lines", "cover")
LINE_FIELDS = ("id", "scope", "quantity", "unit", "rate")
COVER_FIELDS = ("to", "from", "body")
CENT = Decimal("0.01")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class ManifestError(Exception):
    pass


def is_local_route(base_url: str) -> bool:
    """True only for a model endpoint on this machine or a private network."""
    try:
        host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith((".localhost", ".local")):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or addr.is_private or addr.is_link_local or (
        addr.version == 4 and addr in _CGNAT)


def _dec(value, where: str) -> Decimal:
    if isinstance(value, bool):
        raise ManifestError(f"{where} must be a number")
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ManifestError(f"{where} must be a number, got {value!r}") from None
    if not number.is_finite() or number < 0:
        raise ManifestError(f"{where} must be a non-negative number")
    return number


def load_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read manifest: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError("manifest must be a JSON object")
    for key in ("proposal_id", "client", "currency"):
        if not str(data.get(key) or "").strip():
            raise ManifestError(f"manifest needs {key!r}")
    if not _ID.match(str(data["proposal_id"])):
        raise ManifestError("proposal_id may use letters, digits, '.', '_' and '-' only")
    approved = data.get("approved")
    if not (isinstance(approved, dict) and approved.get("by") and approved.get("on")):
        raise ManifestError("manifest is not approved: add {\"approved\": {\"by\": ..., \"on\": ...}} "
                            "after the user signs off the estimate")
    lines = data.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ManifestError("manifest needs a non-empty 'lines' list")
    seen = set()
    for i, line in enumerate(lines):
        if not isinstance(line, dict):
            raise ManifestError(f"lines[{i}] must be an object")
        lid = str(line.get("id") or "").strip()
        if not lid or lid in seen:
            raise ManifestError(f"lines[{i}] needs a unique 'id'")
        seen.add(lid)
        if not str(line.get("scope") or "").strip():
            raise ManifestError(f"line {lid} needs 'scope'")
        _dec(line.get("quantity"), f"line {lid} quantity")
        _dec(line.get("rate"), f"line {lid} rate")
    return data


def priced_lines(data: dict) -> tuple[list[dict], Decimal]:
    out, total = [], Decimal(0)
    for line in data["lines"]:
        qty, rate = _dec(line["quantity"], "quantity"), _dec(line["rate"], "rate")
        amount = (qty * rate).quantize(CENT, rounding=ROUND_HALF_UP)
        total += amount
        out.append({"id": str(line["id"]), "scope": str(line["scope"]),
                    "unit": str(line.get("unit") or ""), "quantity": qty, "rate": rate,
                    "amount": amount})
    return out, total


def _places(value: Decimal) -> int:
    """Decimals to print: two, or more when the approved value has more."""
    exponent = value.normalize().as_tuple().exponent
    return max(2, -exponent) if isinstance(exponent, int) else 2


def _money(value: Decimal, currency: str, places: int = 2) -> str:
    return f"{currency} {value.quantize(Decimal(1).scaleb(-places)):,}"


def _qty(value: Decimal) -> str:
    return f"{value.normalize():f}"


# ---- disclosure scan -------------------------------------------------------

def _walk(node, internal: bool, texts: set, numbers: set) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _walk(value, internal or key == "internal", texts, numbers)
    elif isinstance(node, list):
        for value in node:
            _walk(value, internal, texts, numbers)
    elif internal:
        if isinstance(node, str) and len(node.strip()) >= 4:
            texts.add(node.strip())
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            numbers.add(Decimal(str(node)))


def private_values(data: dict) -> tuple[set[str], set[Decimal]]:
    """Text and numbers the client must never see: every internal subtree,
    plus every field the builder does not copy out."""
    texts: set[str] = set()
    numbers: set[Decimal] = set()
    for key, value in data.items():
        _walk(value, key not in TOP_FIELDS or key == "internal", texts, numbers)
    for line in data.get("lines") or []:
        if isinstance(line, dict):
            for key, value in line.items():
                _walk(value, key not in LINE_FIELDS, texts, numbers)
    cover = data.get("cover")
    if isinstance(cover, dict):
        for key, value in cover.items():
            _walk(value, key not in COVER_FIELDS, texts, numbers)
    return texts, numbers


def _client_numbers(data: dict) -> set[Decimal]:
    try:
        lines, total = priced_lines(data)
    except ManifestError:
        return set()
    nums = {total}
    for line in lines:
        nums.update((line["quantity"], line["rate"], line["amount"]))
    return nums


def _parts(path: Path) -> dict[str, str]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            return {n: zf.read(n).decode("utf-8", "replace")
                    for n in zf.namelist() if n.endswith((".xml", ".rels", ".vml"))}
    return {path.name: path.read_text(encoding="utf-8-sig", errors="replace")}


# Element boundaries that separate visible text; every other tag is dropped, so
# Word runs split by formatting (<w:r>...</w:r><w:r>) and rich-text runs in an
# Excel shared string (<r><t>..</t></r><r>) join back into one string.
_BREAK_TAG = re.compile(r"</(?:w:p|w:tc|si|c|row|is|definedName)>|<w:(?:tab|br|cr)\b[^>]*/>")
_ANY_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")
# Parts holding only layout/metadata numbers (counts, widths, theme values):
# a private number colliding with them is not a disclosure.
_LAYOUT_PART = re.compile(r"(^|/)(app\.xml|styles\.xml|theme\d*\.xml|settings\.xml|fontTable\.xml|"
                          r"webSettings\.xml|numbering\.xml|calcChain\.xml|\[Content_Types\]\.xml)$"
                          r"|\.rels$", re.IGNORECASE)


def _visible_text(name: str, body: str) -> str:
    if name.endswith((".xml", ".rels", ".vml")):
        body = _ANY_TAG.sub("", _BREAK_TAG.sub("\n", body))
    return html.unescape(body)


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text).casefold()


_HIDDEN_SHEET = re.compile(r'<sheet\b[^>]*\bstate="(?:hidden|veryHidden)"[^>]*>')
_SHEET_NAME = re.compile(r'\bname="([^"]*)"')
# Excel notes/threaded comments (xl/comments*.xml, xl/comments/, xl/threadedComments/, VML
# note shapes) and Word comments (word/comments*.xml).
_COMMENT_PART = re.compile(r"(^|/)(comments?[^/]*\.xml|comments/|threadedComments/|persons/|"
                           r"drawings/vmlDrawing)", re.IGNORECASE)


def scan(path: Path, texts: set[str], numbers: set[Decimal]) -> list[str]:
    findings = []
    parts = _parts(path)
    for name, body in parts.items():
        if _COMMENT_PART.search(name):
            findings.append(f"{path.name}: comment/note part {name}")
        if name.endswith("docProps/custom.xml") and "<property" in body:
            findings.append(f"{path.name}: custom document properties")
        for match in _HIDDEN_SHEET.finditer(body):
            name_match = _SHEET_NAME.search(match.group(0))
            findings.append(f"{path.name}: hidden worksheet "
                            f"{html.unescape(name_match.group(1)) if name_match else '?'!r}")
        visible = _visible_text(name, body)
        lowered = _norm(visible)
        for text in texts:
            if _norm(text) in lowered:
                findings.append(f"{path.name}: internal text {text[:40]!r} in {name}")
        if _LAYOUT_PART.search(name):
            continue
        # Office writes the current clock into core properties. A minute or
        # second matching a rate must not make the same build fail intermittently.
        if name == "docProps/core.xml":
            visible = re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?", " ", visible)
        for number in numbers:
            for token in {f"{number:,.2f}", f"{number:.2f}", _qty(number)}:
                if len(token.replace(".", "").replace(",", "")) < 2:
                    continue
                if re.search(rf"(?<![\d.,]){re.escape(token)}(?![\d]|[.,]\d)", visible):
                    findings.append(f"{path.name}: internal number {token} in {name}")
                    break
    return sorted(set(findings))


def check(data: dict, files: list[Path]) -> list[str]:
    texts, numbers = private_values(data)
    numbers -= _client_numbers(data)
    findings = []
    for path in files:
        findings.extend(scan(path, texts, numbers))
    return findings


# ---- build -----------------------------------------------------------------

def _run_helper(script: str, spec: dict, spec_path: Path, output: Path) -> None:
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    try:
        proc = subprocess.run([sys.executable, str(HERE / script), str(spec_path), str(output)],
                              capture_output=True, text=True, encoding="utf-8", check=False,
                              timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise ManifestError(f"{script} did not finish within 300 s") from exc
    finally:
        spec_path.unlink()
    if proc.returncode != 0:
        raise ManifestError(f"{script} failed: {proc.stderr.strip()[-400:]}")


def _xlsx_spec(data: dict, lines: list[dict], total: Decimal) -> dict:
    fmt = '#,##0.00'
    rows: list[list] = [["ID", "Scope", "Quantity", "Unit", f"Rate ({data['currency']})",
             f"Amount ({data['currency']})"]]
    rows += [[ln["id"], ln["scope"], float(ln["quantity"]), ln["unit"],
              {"value": float(ln["rate"]), "format": "#,##0." + "0" * _places(ln["rate"])},
              {"value": float(ln["amount"]), "format": fmt}] for ln in lines]
    rows.append(["", {"value": "Total", "bold": True}, "", "", "",
                 {"value": float(total), "format": fmt, "bold": True}])
    return {"sheets": [{"name": "Budget", "rows": rows, "freeze_panes": "A2",
                        "column_widths": {"A": 10, "B": 44, "C": 10, "D": 10, "E": 14, "F": 16}}]}


def _docx_spec(data: dict, lines: list[dict], total: Decimal) -> dict:
    cur = data["currency"]
    meta = f"Proposal {data['proposal_id']} for {data['client']}"
    if data.get("valid_until"):
        meta += f", valid until {data['valid_until']}"
    blocks: list[dict] = [{"type": "heading", "text": str(data.get("title") or "Proposal"), "level": 1},
              {"type": "paragraph", "text": meta + "."}]
    if data.get("summary"):
        blocks.append({"type": "paragraph", "text": str(data["summary"])})
    blocks += [
        {"type": "heading", "text": "Scope and pricing", "level": 2},
        {"type": "table", "header": ["ID", "Scope", "Quantity", "Rate", "Amount"],
         "rows": [[ln["id"], ln["scope"], f"{_qty(ln['quantity'])} {ln['unit']}".strip(),
                   _money(ln["rate"], cur, _places(ln["rate"])), _money(ln["amount"], cur)]
                  for ln in lines],
         "header_bold": True},
        {"type": "paragraph", "runs": [{"text": "Total: ", "bold": True},
                                       {"text": _money(total, cur)}]},
    ]
    return {"blocks": blocks}


def _cover_note(data: dict, total: Decimal, files: list[str]) -> str:
    cover: dict = data["cover"] if isinstance(data.get("cover"), dict) else {}
    to = cover.get("to") or data["client"]
    lines: list[str] = ["<!-- DRAFT: not sent. Review, then send from your own mail client. -->",
             f"To: {to}",
             f"Subject: {data.get('title') or 'Proposal'} ({data['proposal_id']})",
             "", f"Hello {to},", ""]
    if cover.get("body"):
        lines += [str(cover["body"]), ""]
    lines += [f"The proposed total is {_money(total, data['currency'])}"
              + (f", valid until {data['valid_until']}." if data.get("valid_until") else "."),
              "", "Attached:"] + [f"- {name}" for name in files]
    if cover.get("from"):
        lines += ["", "Best regards,", str(cover["from"])]
    return "\n".join(lines) + "\n"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(manifest: Path, out_dir: Path, route: str) -> tuple[int, dict]:
    data = load_manifest(manifest)
    if data.get("local_only") and not is_local_route(route):
        return 3, {"error": "stop: manifest is local_only and no verified local model route was given",
                   "route_base_url": route or None}
    lines, total = priced_lines(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = data["proposal_id"]
    # Build and check in a private staging dir; publish only a clean bundle so a
    # failed rebuild never deletes the previous files (or their hand edits).
    stage = Path(tempfile.mkdtemp(prefix=f".{pid}-build-", dir=out_dir))
    docx, xlsx, note = (stage / f"{pid}-scope.docx", stage / f"{pid}-budget.xlsx",
                        stage / f"{pid}-cover-note.md")
    files = [docx, xlsx, note]
    try:
        _run_helper("xlsx_create.py", _xlsx_spec(data, lines, total), stage / "xlsx.json", xlsx)
        _run_helper("docx_create.py", _docx_spec(data, lines, total), stage / "docx.json", docx)
        note.write_text(_cover_note(data, total, [docx.name, xlsx.name]), encoding="utf-8")
        findings = check(data, files)
        if findings:
            return 1, {"error": "disclosure check failed; nothing written to the output "
                                "folder (earlier files untouched)", "findings": findings}
        hashes = {p.name: _sha(p) for p in files}
        for path in files:
            os.replace(path, out_dir / path.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return 0, {"ok": True, "proposal_id": pid, "currency": data["currency"],
               "total": f"{total:.2f}",
               "lines": [{"id": ln["id"], "amount": f"{ln['amount']:.2f}"} for ln in lines],
               "manifest_sha256": _sha(manifest),
               "files": hashes, "cover_note_sent": False}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="generate scope .docx, budget .xlsx and unsent cover note")
    b.add_argument("manifest")
    b.add_argument("out_dir")
    b.add_argument("--route-base-url", default="",
                   help="model endpoint of this session (`hermes config get model.base_url`); "
                        "required to be local when the manifest says local_only")
    c = sub.add_parser("check", help="scan finished files for internal data")
    c.add_argument("manifest")
    c.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    try:
        if args.command == "build":
            code, result = build(Path(args.manifest), Path(args.out_dir), args.route_base_url)
        else:
            findings = check(load_manifest(Path(args.manifest)), [Path(f) for f in args.files])
            code, result = (1 if findings else 0), {"ok": not findings, "findings": findings}
    except ManifestError as exc:
        code, result = 2, {"error": str(exc)}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
