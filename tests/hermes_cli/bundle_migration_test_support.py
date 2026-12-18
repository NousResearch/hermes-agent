"""Shared test fixtures for bundled desktop source-to-bundle migration tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return proc.stdout.strip()



def _init_source_repo(
    repo: Path,
    *,
    origin_url: str = "https://github.com/NousResearch/hermes-agent.git",
    version: str = "0.24.0",
    with_remote_ref: bool = True,
) -> str:
    """Create a real git checkout of a minimal Hermes source tree with origin/main."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "hermes_cli").mkdir(parents=True, exist_ok=True)
    (repo / "hermes_cli" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (repo / "hermes_cli" / "main.py").write_text("def main(): return 0\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(f'[project]\nname = "hermes-agent"\nversion = "{version}"\n', encoding="utf-8")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "remote", "add", "origin", origin_url)
    head = _git(repo, "rev-parse", "HEAD")
    if with_remote_ref:
        _git(repo, "update-ref", "refs/remotes/origin/main", head)
        _git(repo, "branch", "--set-upstream-to=origin/main", "main")
    return head



def _seed_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    import hermes_cli.bundle_migration.inspect as inspect_mod
    import hermes_cli.bundle_migration.launchers as launchers_mod

    fake_home = tmp_path / "userhome"
    fake_home.mkdir()
    hermes_home = fake_home / ".hermes"
    hermes_home.mkdir()
    fake_sys_apps = tmp_path / "sys-applications"
    fake_sys_apps.mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_REAL_HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    if sys.platform != "win32":
        import os
        import pwd

        real_pw = pwd.getpwuid(os.getuid())
        fake_pw = pwd.struct_passwd(
            (real_pw.pw_name, real_pw.pw_passwd, real_pw.pw_uid, real_pw.pw_gid, real_pw.pw_gecos, str(fake_home), real_pw.pw_shell)
        )
        monkeypatch.setattr(pwd, "getpwuid", lambda _uid: fake_pw)
    # Isolate macOS /Applications discovery across every test so host apps are never inspected or deleted.
    orig_gui = launchers_mod.find_source_gui_leftovers
    monkeypatch.setattr(
        inspect_mod,
        "find_source_gui_leftovers",
        lambda sr, hh, **kw: orig_gui(
            sr, hh, mac_applications_dirs=(fake_sys_apps, fake_home / "Applications"), **kw
        ),
    )
    return fake_home, hermes_home



def _record_source_python(home: Path) -> Path:
    from hermes_cli import _launchers

    store = home / "tools"
    python = store / "managed" / ("python.exe" if _launchers._is_windows() else "bin/python3")
    python.parent.mkdir(parents=True)
    python.touch()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "managed"}}}), encoding="utf-8")
    return python


def _fake_bundle_root(tmp_path: Path) -> Path:
    bundle = tmp_path / "Applications" / "Hermes Agent.app" / "Contents" / "Resources" / "agent-payload" / "hermes-agent"
    bundle.mkdir(parents=True)
    (bundle / "install-stamp.json").write_text(
        json.dumps({"payload": "bundled", "distribution": "desktop-app", "updateMechanism": "electron-updater"}),
        encoding="utf-8",
    )
    return bundle

