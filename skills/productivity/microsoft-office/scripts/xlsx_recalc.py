#!/usr/bin/env python3
"""Recalculate a workbook's formulas headlessly with LibreOffice.

openpyxl never computes formulas. This script shells out to `soffice`
(LibreOffice) to open the workbook, recalculate, and re-save it, so
cached formula results become available to `xlsx_read.py --data-only`
and `--formulas`.

Behavior:
  * soffice on PATH: converts the file to .xlsx in a temp dir (which
    recalculates all formulas) and replaces the original (or writes
    --out). Prints {"recalculated": true, ...} and exits 0.
  * soffice absent: prints {"recalculated": false, "reason": ...} with
    installation guidance and STILL exits 0 — callers can branch on the
    JSON instead of the exit code.

Note: LibreOffice recalculates .xlsx on load per its default
calculation settings; conversion re-saves with fresh cached values.

Usage:
  xlsx_recalc.py book.xlsx
  xlsx_recalc.py book.xlsx --out recalced.xlsx
  xlsx_recalc.py book.xlsx --timeout 120
"""
from __future__ import annotations

import argparse
import json
import ntpath
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _resolve_soffice_path(soffice, *, is_windows=None):
    """Prefer sibling soffice.com over soffice.exe on Windows.

    soffice.exe is a GUI-subsystem wrapper that returns immediately;
    soffice.com is the console wrapper that waits for conversion to finish.
    """
    if not soffice:
        return soffice
    if is_windows is None:
        is_windows = sys.platform == "win32"
    if is_windows and soffice.lower().endswith(".exe"):
        com_path = soffice[:-4] + ".com"
        if os.path.isfile(com_path):
            return com_path
    return soffice


def _build_soffice_cmd(soffice, profile_dir, out_dir, src):
    """Build headless LibreOffice recalculation command with an isolated profile."""
    return [
        soffice,
        "--headless",
        "--norestore",
        f"-env:UserInstallation={Path(profile_dir).resolve().as_uri()}",
        "--calc",
        "--convert-to",
        "xlsx:Calc MS Excel 2007 XML",
        "--outdir",
        out_dir,
        str(src),
    ]


def _build_soffice_env(soffice, tmp_dir, base_env=None, *, is_windows=None, pathsep=None):
    """Build subprocess environment for headless LibreOffice recalculation.

    On Windows, inherit base_env (SystemRoot, TEMP, APPDATA, etc.) so
    LibreOffice can initialize, and prepend the soffice directory with
    ``os.pathsep`` (';'). On POSIX, keep a minimal environment with HOME
    isolated to ``tmp_dir``.
    """
    if is_windows is None:
        is_windows = sys.platform == "win32"
    if pathsep is None:
        pathsep = os.pathsep
    if is_windows:
        env = dict(os.environ if base_env is None else base_env)
        soffice_dir = ntpath.dirname(soffice)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{soffice_dir}{pathsep}{existing_path}" if existing_path else soffice_dir
        env["HOME"] = tmp_dir
        return env
    return {
        "HOME": tmp_dir,
        "PATH": f"{Path(soffice).parent.as_posix()}{pathsep}/usr/bin{pathsep}/bin",
    }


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

    soffice = _resolve_soffice_path(shutil.which("soffice"))
    if not soffice:
        print(json.dumps({
            "ok": True, "recalculated": False,
            "reason": "LibreOffice (soffice) not found on PATH",
            "guidance": "Install LibreOffice (e.g. `apt install "
                        "libreoffice-calc` or `brew install --cask "
                        "libreoffice`), or open the file in Excel/"
                        "LibreOffice once and re-save it.",
        }, ensure_ascii=False))
        return 0

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        profile_dir = Path(tmp) / "lo_profile"
        profile_dir.mkdir(exist_ok=True)
        proc = subprocess.run(
            _build_soffice_cmd(soffice, profile_dir, tmp, src),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=args.timeout,
            env=_build_soffice_env(soffice, tmp), check=False)
        produced = Path(tmp) / (src.stem + ".xlsx")
        if proc.returncode != 0 or not produced.exists():
            print(json.dumps({"ok": False,
                              "error": "soffice conversion failed",
                              "stderr": proc.stderr.strip()[-500:]}),
                  file=sys.stderr)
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
