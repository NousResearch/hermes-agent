#!/usr/bin/env python3
"""Recalculate a workbook's formulas headlessly with LibreOffice.

openpyxl never computes formulas. This script shells out to `soffice`
(LibreOffice) to open the workbook, recalculate, and re-save it, so
cached formula results become available to `xlsx_read.py --data-only`
and `--formulas`.

Behavior:
  * soffice on PATH: converts the file to .xlsx in a temp dir and replaces
    the original (or writes --out). Prints {"recalculated": true, ...} and
    exits 0.
  * soffice absent: prints {"recalculated": false, "reason": ...} with
    installation guidance and STILL exits 0 — callers can branch on the
    JSON instead of the exit code.

LibreOffice keeps the cached results of .xlsx files by default ("never
recalculate" on load), so a stale total would survive a plain conversion.
Each run uses a throwaway LibreOffice profile set to always recalculate.
External links are not refreshed: their cells keep the values cached from
the linked book (see xlsx_receipt.py for a read-only check that says so).

Usage:
  xlsx_recalc.py book.xlsx
  xlsx_recalc.py book.xlsx --out recalced.xlsx
  xlsx_recalc.py book.xlsx --timeout 120
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# "Recalculation on File Load" = Always (0) for Excel 2007+ and ODF files;
# links stay un-updated (Calc link update mode 1 = never) so nothing is fetched.
_PROFILE_XCU = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
<item oor:path="/org.openoffice.Office.Calc/Formula/Load"><prop oor:name="OOXMLRecalcMode" oor:op="fuse"><value>0</value></prop></item>
<item oor:path="/org.openoffice.Office.Calc/Formula/Load"><prop oor:name="ODFRecalcMode" oor:op="fuse"><value>0</value></prop></item>
<item oor:path="/org.openoffice.Office.Calc/Content/Update"><prop oor:name="Link" oor:op="fuse"><value>1</value></prop></item>
</oor:items>
"""


class RecalcError(RuntimeError):
    """LibreOffice ran but produced no recalculated workbook."""


def soffice_path():
    return shutil.which("soffice")


def _soffice_env(home):
    path = os.pathsep.join([str(Path(soffice_path()).parent), "/usr/bin", "/bin"])
    return {"HOME": home, "PATH": path}


def engine_version(timeout=60):
    """'LibreOffice 7.x.y' as reported by the binary that will recalculate."""
    soffice = soffice_path()
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run([soffice, "--version"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout,
                              env=_soffice_env(tmp), check=False)
    words = proc.stdout.split()
    return " ".join(words[:2]) if len(words) >= 2 else "LibreOffice (version unknown)"


def recalc_copy(src, out_dir, timeout=180):
    """Recalculate SRC into OUT_DIR with a private always-recalculate profile."""
    soffice = soffice_path()
    profile = Path(out_dir) / "lo-profile"
    (profile / "user").mkdir(parents=True, exist_ok=True)
    (profile / "user" / "registrymodifications.xcu").write_text(_PROFILE_XCU, encoding="utf-8")
    produced_dir = Path(out_dir) / "out"
    proc = subprocess.run(
        [soffice, f"-env:UserInstallation={profile.resolve().as_uri()}", "--headless",
         "--calc", "--convert-to", "xlsx:Calc MS Excel 2007 XML",
         "--outdir", str(produced_dir), str(src)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, env=_soffice_env(str(out_dir)), check=False)
    produced = produced_dir / (Path(src).stem + ".xlsx")
    if proc.returncode != 0 or not produced.exists():
        raise RecalcError(proc.stderr.strip()[-500:])
    return produced


def count_cached(path):
    """Number of formula cells with a cached value present."""
    from openpyxl import load_workbook
    wb_f = load_workbook(path, data_only=False)
    wb_v = load_workbook(path, data_only=True)
    formulas = cached = 0
    for name in wb_f.sheetnames:
        ws_f, ws_v = wb_f[name], wb_v[name]
        for row in ws_f.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formulas += 1
                    if ws_v[cell.coordinate].value is not None:
                        cached += 1
    return formulas, cached


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Recalculate .xlsx formulas headlessly via LibreOffice.")
    ap.add_argument("file", help="path to .xlsx file")
    ap.add_argument("--out", help="output path (default: replace input)")
    ap.add_argument("--timeout", type=int, default=180,
                    help="seconds to wait for soffice (default 180)")
    args = ap.parse_args(argv)

    src = Path(args.file).resolve()
    if not src.exists():
        print(json.dumps({"ok": False, "error": f"no such file: {src}"}),
              file=sys.stderr)
        return 1

    if not soffice_path():
        print(json.dumps({
            "ok": True, "recalculated": False,
            "reason": "LibreOffice (soffice) not found on PATH",
            "guidance": "Install LibreOffice (e.g. `apt install "
                        "libreoffice-calc` or `brew install --cask "
                        "libreoffice`), or open the file in Excel/"
                        "LibreOffice once and re-save it.",
        }, ensure_ascii=False))
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        try:
            produced = recalc_copy(src, tmp, args.timeout)
        except RecalcError as exc:
            print(json.dumps({"ok": False, "error": "soffice conversion failed",
                              "stderr": str(exc)}), file=sys.stderr)
            return 1
        formulas, cached = count_cached(produced)
        dest = Path(args.out).resolve() if args.out else src
        shutil.copyfile(produced, dest)

    print(json.dumps({
        "ok": True, "recalculated": True, "output": str(dest),
        "formula_cells": formulas, "with_cached_values": cached,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        sys.exit(1)
