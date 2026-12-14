"""The headless runner fails on timeout and skips cleanly when the provider key is absent."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "integrations" / "ci_review"
sys.path.insert(0, str(ROOT))

import review_run


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                              encoding="utf-8").stdout.strip()

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")
    (repo / "a.py").write_text("print(1)\n")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "-m", "head")
    return repo, base, git("rev-parse", "HEAD")


def _run(tmp_path: Path, hermes: str, *extra: str) -> tuple[int, dict]:
    repo, base, head = _repo(tmp_path)
    out = tmp_path / "report.json"
    rc = review_run.main(["--repo-dir", str(repo), "--repo", "org/repo", "--number", "7", "--base", base,
                          "--head", head, "--provider", "custom", "--model", "m", "--hermes", hermes,
                          "--work-dir", str(tmp_path), "--out", str(out), *extra])
    return rc, json.loads(out.read_text())


@pytest.mark.platforms("posix")
def test_timeout_is_a_failure_and_kills_the_run(tmp_path):
    marker = tmp_path / "survived"
    script = tmp_path / "slow_hermes.py"
    script.write_text(f"import time, pathlib\ntime.sleep(30)\npathlib.Path({str(marker)!r}).write_text('x')\n")
    rc, report = _run(tmp_path, f"{sys.executable} {script}", "--timeout", "2")
    assert rc == 4 and report["status"] == "timeout" and report["findings"] == []
    assert not marker.exists()


def test_missing_provider_key_skips_without_running_hermes(tmp_path, monkeypatch):
    monkeypatch.delenv("REVIEW_KEY", raising=False)
    rc, report = _run(tmp_path, f"{sys.executable} -c raise SystemExit(9)", "--require-env", "REVIEW_KEY")
    assert rc == 0 and report["status"] == "skipped" and "REVIEW_KEY" in report["error"]
