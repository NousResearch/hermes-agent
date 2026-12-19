"""The headless runner fails on timeout and skips cleanly when the provider key is absent."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.waiting import wait_until

ROOT = Path(__file__).resolve().parents[3] / "integrations" / "ci_review"
sys.path.insert(0, str(ROOT))

import review_run


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        cmd = ["git", "-C", str(repo), *args]
        return subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")
    (repo / "a.py").write_text("print(1)\n", encoding="utf-8")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "-m", "head")
    return repo, base, git("rev-parse", "HEAD")


def _run(tmp_path: Path, hermes: str, *extra: str) -> tuple[int, dict]:
    repo, base, head = _repo(tmp_path)
    out = tmp_path / "report.json"
    rc = review_run.main(["--repo-dir", str(repo), "--repo", "org/repo", "--number", "7", "--base", base,
                          "--head", head, "--provider", "custom", "--model", "m", "--hermes", hermes,
                          "--key-var", "OPENAI_API_KEY",
                          "--work-dir", str(tmp_path), "--out", str(out), *extra])
    return rc, json.loads(out.read_text(encoding="utf-8-sig"))


@pytest.mark.platforms("posix")
def test_timeout_is_a_failure_and_kills_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_REVIEW_API_KEY", "k")
    marker = tmp_path / "survived"
    script = tmp_path / "slow_hermes.py"
    script.write_text(f"import time, pathlib\ntime.sleep(30)\npathlib.Path({str(marker)!r}).write_text('x')\n", encoding="utf-8")
    rc, report = _run(tmp_path, f"{sys.executable} {script}", "--timeout", "2")
    assert rc == 4 and report["status"] == "timeout" and report["findings"] == []
    assert not marker.exists()


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # the orphaned helper is reparented away; the run's tag scopes the kill
def test_timeout_kills_a_helper_that_left_the_process_group(tmp_path, monkeypatch):
    # Real `hermes chat` starts its sessions-only gateway with setsid, out of reach of killpg.
    monkeypatch.setenv("HERMES_REVIEW_API_KEY", "k")
    pid_file = tmp_path / "helper.pid"
    script = tmp_path / "hermes_with_helper.py"
    script.write_text("import pathlib, subprocess, sys, time\n"
                      "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                      f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))\n"
                      "time.sleep(30)\n", encoding="utf-8")
    rc, report = _run(tmp_path, f"{sys.executable} {script}", "--timeout", "2")
    assert rc == 4 and report["status"] == "timeout"
    pid = int(pid_file.read_text())

    def gone() -> bool:
        try:
            return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] in ("Z", "X")
        except OSError:
            return True

    wait_until(gone, timeout=5, what="the detached helper to be killed")


def test_missing_provider_key_skips_without_running_hermes(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_REVIEW_API_KEY", raising=False)
    rc, report = _run(tmp_path, f"{sys.executable} -c raise SystemExit(9)")
    assert rc == 0 and report["status"] == "skipped" and "HERMES_REVIEW_API_KEY" in report["error"]
