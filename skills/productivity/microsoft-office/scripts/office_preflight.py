#!/usr/bin/env python3
"""Check what this host can really do with Office files before a private job.

Run it with the same interpreter and on the same host that will do the work
(the terminal backend, not the machine showing the chat). It authors a
harmless fixture of each format inside a throwaway folder under --dest,
reads it back, deletes it, and reports separately:

  * create  - can this interpreter author and re-read docx/pptx/xlsx?
  * verify  - can this host recalculate formulas (LibreOffice) and render
              pages to images (LibreOffice + poppler)? With --probe, the
              recalculation is exercised on the fixture, not just looked up.
  * destination - is the output folder writable?
  * model_route - a non-loopback base URL is reported as not on-device.
              A loopback URL is flagged but left unverified (it can be a
              tunnel or proxy); a remote gateway is never on-device just
              because the app showing the chat is local. Credentials in
              the URL are never echoed.

It never installs anything, never downloads, never changes the model, and
reads no user files. Always exits 0 with JSON so callers branch on fields.

Usage:
  office_preflight.py --dest ~/reports
  office_preflight.py --dest ~/reports --probe
  office_preflight.py --dest . --model-base-url http://127.0.0.1:11434/v1
"""
from __future__ import annotations

import argparse
import importlib.util
import ipaddress
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from pptx_render import find_tools  # sibling helper; stdlib-only at import

HERE = Path(__file__).resolve().parent
MODULES = {"docx": "docx", "pptx": "pptx", "xlsx": "openpyxl"}


def _fixture_docx(path):
    import docx
    doc = docx.Document()
    doc.add_paragraph("preflight fixture")
    doc.save(path)
    return docx.Document(path).paragraphs[0].text == "preflight fixture"


def _fixture_pptx(path):
    import pptx
    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "preflight fixture"
    prs.save(path)
    return pptx.Presentation(path).slides[0].shapes.title.text == "preflight fixture"


def _fixture_xlsx(path):
    import openpyxl
    wb = openpyxl.Workbook()
    wb.active["A1"], wb.active["A2"] = 1, "=A1+1"
    wb.save(path)
    return openpyxl.load_workbook(path).active["A2"].value == "=A1+1"


FIXTURES = {"docx": _fixture_docx, "pptx": _fixture_pptx, "xlsx": _fixture_xlsx}


def check_create(fmt, workdir):
    module = MODULES[fmt]
    if importlib.util.find_spec(module) is None:
        return {"ok": False, "missing": [module]}
    try:
        ok = FIXTURES[fmt](workdir / f"fixture.{fmt}")
    except ImportError:
        return {"ok": False, "missing": [module]}
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": bool(ok)}


def probe_recalc(workdir, timeout):
    """Run the shipped xlsx_recalc.py on the fixture, exactly as a job would."""
    src, out = workdir / "fixture.xlsx", workdir / "recalc.xlsx"
    try:
        proc = subprocess.run(
            [sys.executable, str(HERE / "xlsx_recalc.py"), str(src),
             "--out", str(out), "--timeout", str(timeout)],
            capture_output=True, text=True, encoding="utf-8",
            stdin=subprocess.DEVNULL, timeout=timeout + 30, check=False)
        result = json.loads(proc.stdout or proc.stderr or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return bool(result.get("recalculated")) and result.get("with_cached_values", 0) > 0


def check_verify(workdir, probe, timeout, create):
    # Same discovery as the helpers that do the work (pptx_render.py and
    # xlsx_recalc.py look up `soffice` only), so a step reported available
    # here is one those helpers will actually run.
    soffice, _splitter, render_missing = find_tools()
    office = [] if soffice else ["soffice"]
    recalc_missing = office + list(create["xlsx"].get("missing", []))
    recalc = {"available": not recalc_missing, "missing": recalc_missing}
    if probe and not recalc_missing:
        if create["xlsx"]["ok"]:
            recalc["probed"] = probe_recalc(workdir, timeout)
        else:
            recalc.update(probed=False, error="xlsx fixture could not be created")
        recalc["available"] = recalc["probed"]
    return {"xlsx_recalc": recalc,
            "render": {"available": not render_missing, "missing": render_missing},
            "pdf_export": {"available": not office, "missing": office}}


def classify_route(base_url):
    if not base_url:
        return {"base_url": None, "on_device": None,
                "note": "model endpoint not given; do not call the job on-device"}
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    # Never echo credentials: drop user:password, query and fragment.
    shown = f"{parsed.scheme}://{host}" + (f":{parsed.port}" if parsed.port else "") + parsed.path
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback:
        return {"base_url": shown, "host": host, "loopback": False, "on_device": False}
    return {"base_url": shown, "host": host, "loopback": True, "on_device": None,
            "note": "loopback endpoint, but it may be a tunnel or proxy to a "
                    "remote service; local inference is not verified"}


def summarize(report):
    lines = []
    made = [f for f, r in report["create"].items() if r["ok"]]
    lines.append(f"can author: {', '.join(made) or 'nothing'}")
    for name, item in report["verify"].items():
        if not item["available"]:
            why = ", ".join(item.get("missing") or []) or "probe failed"
            lines.append(f"cannot {name.replace('_', ' ')} here (missing: {why})")
    if not report["destination"]["writable"]:
        lines.append("destination is not writable")
    route = report["model_route"]["on_device"]
    lines.append({True: "model endpoint is on this device",
                  False: "model endpoint is remote, not on-device",
                  None: "model endpoint not verified as on-device"}[route])
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=".", help="folder the job will write to")
    ap.add_argument("--model-base-url", help="base URL of the model endpoint in use")
    ap.add_argument("--probe", action="store_true",
                    help="exercise LibreOffice recalculation on the fixture")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args(argv)

    dest = Path(args.dest).expanduser().resolve()
    report = {"host": {"node": platform.node(), "system": platform.system(),
                       "python": sys.executable},
              "destination": {"path": str(dest), "writable": False},
              "create": {}, "installs_attempted": False}
    try:
        workdir = Path(tempfile.mkdtemp(prefix=".office-preflight-", dir=dest))
        report["destination"]["writable"] = True
    except OSError as exc:
        report["destination"]["error"] = str(exc)
        workdir = Path(tempfile.mkdtemp(prefix="office-preflight-"))
    try:
        for fmt in FIXTURES:
            report["create"][fmt] = check_create(fmt, workdir)
        report["verify"] = check_verify(workdir, args.probe, args.timeout,
                                        report["create"])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    report["model_route"] = classify_route(args.model_base_url)
    report["summary"] = summarize(report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
