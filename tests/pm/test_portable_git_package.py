"""The Git that Desktop puts on a user's computer has to work from any folder (pm/git_packages.py)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pm.git_packages import PortableGit
from pm.store import Store


def _staged(tmp_path: Path) -> Path:
    entry = tmp_path / "App Support's tools" / "portable-git"
    core = entry / "libexec/git-core"
    core.mkdir(parents=True)
    (entry / "share/git-core/templates").mkdir(parents=True)
    (entry / "share/git-core/templates/ours").write_text("", encoding="utf-8")
    for name in ("git", "git-submodule", "git-lfs", "git-credential-manager", "git-credential-manager.dll", "System.Net.dll"):
        (core / name).write_text("", encoding="utf-8")
    (entry / "bin").mkdir()
    PortableGit().stage(Store(tmp_path / "store"), entry, "2.56.1+1", "linux-x64")
    return entry


@pytest.mark.platforms("posix")
def test_stages_git_without_the_programs_it_does_not_need(tmp_path):
    entry = _staged(tmp_path)
    assert {path.name for path in (entry / "libexec/git-core").iterdir()} == {"git", "git-submodule"}
    assert "v2.56.1" in (entry / "NOTICE").read_text(encoding="utf-8")


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_moved_git_makes_repositories_and_the_users_template_setting_wins(tmp_path):
    real = shutil.which("git")
    assert real
    entry = _staged(tmp_path)
    program = entry / "libexec/git-core/git"
    exec_path = subprocess.check_output([real, "--exec-path"], text=True, encoding="utf-8").strip()
    # The system's Git stands in for the pinned one: it reports the folder it was told to use, then works from its own.
    program.write_text(f'#!/bin/sh\n[ "$1" = --exec-path ] && echo "$GIT_EXEC_PATH" && exit\n'
                       f'GIT_EXEC_PATH="{exec_path}" exec "{real}" "$@"\n', encoding="utf-8")
    program.chmod(0o755)
    link = tmp_path / "git link"
    link.symlink_to(entry / "bin/git")
    config = tmp_path / "gitconfig"
    config.write_text("", encoding="utf-8")
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GIT_CONFIG_GLOBAL": str(config)}

    def git(*args: str) -> str:
        return subprocess.run([link, *args], env=env, cwd=tmp_path, capture_output=True, text=True,
                              encoding="utf-8", check=True).stdout.strip()

    assert Path(git("--exec-path")).resolve() == entry / "libexec/git-core"
    git("init", "-q", "first repo")
    assert (tmp_path / "first repo/.git/ours").is_file()

    (tmp_path / "theirs").mkdir()
    (tmp_path / "theirs/mine").write_text("", encoding="utf-8")
    config.write_text(f'[init]\n\ttemplateDir = "{tmp_path}/theirs"\n', encoding="utf-8")
    git("init", "-q", "second")
    assert (tmp_path / "second/.git/mine").is_file()
    assert not (tmp_path / "second/.git/ours").exists()
