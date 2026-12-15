"""Claude Code and Hermes must share one OAuth refresh critical section."""

from __future__ import annotations

import subprocess
import sys

from agent import anthropic_credentials as credentials
from agent.credential_pool import CredentialPool


def test_refresh_lock_matches_claude_code_and_hermes_boundaries(monkeypatch, tmp_path):
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / ".credentials.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))

    current_lock = claude_dir / ".oauth_refresh.lock"
    legacy_lock = tmp_path / ".claude.lock"
    hermes_lock = claude_dir / ".credentials.lock"

    with credentials.claude_code_oauth_refresh_lock(timeout_seconds=2):
        assert current_lock.is_dir()
        assert legacy_lock.is_dir()
        assert hermes_lock.is_file()
        probe = subprocess.run(
            [sys.executable, "-c", (
                "import fcntl,os,sys;"
                "current,legacy,flock_path=sys.argv[1:];"
                "mkdir_blocked=[];"
                "\nfor path in (current,legacy):"
                "\n try: os.mkdir(path); mkdir_blocked.append(False)"
                "\n except FileExistsError: mkdir_blocked.append(True)"
                "\nh=open(flock_path,'a+');"
                "\ntry: fcntl.flock(h.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); flock_blocked=False"
                "\nexcept BlockingIOError: flock_blocked=True"
                "\nprint(int(all(mkdir_blocked) and flock_blocked))"
            ), str(current_lock), str(legacy_lock), str(hermes_lock)],
            check=True, capture_output=True, text=True, timeout=5,
        )
        assert probe.stdout.strip() == "1"

    assert not current_lock.exists()
    assert not legacy_lock.exists()


def test_refresh_lock_refuses_live_claude_code_lock(monkeypatch, tmp_path):
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    current_lock = claude_dir / ".oauth_refresh.lock"
    current_lock.mkdir()
    try:
        with credentials.claude_code_oauth_refresh_lock(timeout_seconds=1):
            raise AssertionError("lock unexpectedly acquired")
    except TimeoutError:
        pass
    finally:
        current_lock.rmdir()


def test_credential_pool_borrowed_claude_refresh_uses_combined_lock(monkeypatch, tmp_path):
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / ".credentials.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))

    class _PoolStub:
        @staticmethod
        def _single_use_refresh_lock_timeout():
            return 2.0

    with CredentialPool._claude_code_credentials_lock(_PoolStub()):
        assert (claude_dir / ".oauth_refresh.lock").is_dir()
        assert (tmp_path / ".claude.lock").is_dir()
        assert (claude_dir / ".credentials.lock").is_file()
