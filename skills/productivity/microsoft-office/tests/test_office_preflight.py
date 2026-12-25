"""Tests for office_preflight.py: the offline capability check run before a
private document job. Subprocess runs only; no network, no installs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "office_preflight.py"


def preflight(tmp_path, *args, tools=(), pythonpath=None):
    bare = tmp_path / "bare-bin"  # a PATH with no LibreOffice and no poppler
    bare.mkdir(exist_ok=True)
    for name in tools:  # stand-in executables that do nothing
        stub = bare / name
        stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)
    env = dict(os.environ, PATH=str(bare), LC_ALL="C", LANG="C")
    if pythonpath:
        env["PYTHONPATH"] = str(pythonpath)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_disconnected_host_can_author_but_not_recalculate(tmp_path):
    dest = tmp_path / "out"
    dest.mkdir()
    report = preflight(tmp_path, "--dest", dest)

    assert report["destination"]["writable"] is True
    for fmt in ("docx", "pptx", "xlsx"):
        assert report["create"][fmt]["ok"] is True, report["create"][fmt]
    recalc = report["verify"]["xlsx_recalc"]
    assert recalc["available"] is False and recalc["missing"] == ["soffice"]
    assert report["verify"]["render"]["available"] is False
    assert report["installs_attempted"] is False
    # The harmless fixture never stays behind in the user's destination.
    assert list(dest.iterdir()) == []


def test_verification_matches_the_shipped_helpers(tmp_path):
    # Only `libreoffice` on PATH: xlsx_recalc.py and pptx_render.py look for
    # `soffice` alone, so the preflight must not promise either step.
    report = preflight(tmp_path, "--dest", tmp_path, "--probe",
                       tools=("libreoffice", "pdftoppm"))
    assert report["verify"]["xlsx_recalc"]["available"] is False
    assert "soffice" in report["verify"]["xlsx_recalc"]["missing"]
    assert report["verify"]["render"]["available"] is False

    # soffice present but openpyxl missing: still structured JSON, and the
    # missing library is named instead of a crash in the --probe step.
    shim = tmp_path / "no-openpyxl" / "openpyxl"
    shim.mkdir(parents=True)
    (shim / "__init__.py").write_text(
        "raise ImportError('No module named openpyxl')\n", encoding="utf-8")
    report = preflight(tmp_path, "--dest", tmp_path, "--probe",
                       tools=("soffice",), pythonpath=shim.parent)
    assert report["create"]["xlsx"] == {"ok": False, "missing": ["openpyxl"]}
    recalc = report["verify"]["xlsx_recalc"]
    assert recalc["available"] is False and "openpyxl" in recalc["missing"]


def test_model_route_never_claims_on_device(tmp_path):
    remote = preflight(tmp_path, "--dest", tmp_path,
                       "--model-base-url", "https://gateway.example.com/v1")
    loop = preflight(tmp_path, "--dest", tmp_path, "--model-base-url",
                     "http://user:s3cret@127.0.0.1:11434/v1?api_key=s3cret")
    unknown = preflight(tmp_path, "--dest", tmp_path)

    assert remote["model_route"]["on_device"] is False
    # A loopback URL can be a tunnel or proxy to a remote service.
    assert loop["model_route"]["on_device"] is None
    assert loop["model_route"]["loopback"] is True
    assert "s3cret" not in json.dumps(loop)
    assert unknown["model_route"]["on_device"] is None
