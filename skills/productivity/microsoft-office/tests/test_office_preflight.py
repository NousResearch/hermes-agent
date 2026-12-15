"""Tests for office_preflight.py: the offline capability check run before a
private document job. Subprocess runs only; no network, no installs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "office_preflight.py"


def preflight(tmp_path, *args):
    bare = tmp_path / "bare-bin"  # a PATH with no LibreOffice and no poppler
    bare.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=str(bare), LC_ALL="C", LANG="C")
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


def test_model_route_is_on_device_only_for_loopback(tmp_path):
    remote = preflight(tmp_path, "--dest", tmp_path,
                       "--model-base-url", "https://gateway.example.com/v1")
    local = preflight(tmp_path, "--dest", tmp_path,
                      "--model-base-url", "http://127.0.0.1:11434/v1")
    unknown = preflight(tmp_path, "--dest", tmp_path)

    assert remote["model_route"]["on_device"] is False
    assert local["model_route"]["on_device"] is True
    assert unknown["model_route"]["on_device"] is None
