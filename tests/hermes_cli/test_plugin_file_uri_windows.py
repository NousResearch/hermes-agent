"""Native Windows plugin clones retain file URI support in MSYS sessions."""

import shutil
import subprocess

import pytest


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("msys", [False, True])
@pytest.mark.parametrize("pinned", [False, True])
def test_plugin_file_uri_clone_and_fetch(tmp_path, monkeypatch, msys, pinned):
    from hermes_cli import plugins_cmd

    git = shutil.which("git")
    assert git
    source = tmp_path / "plugin source ü # %"
    source.mkdir()
    for args in (["init", "-q"], ["-c", "user.name=Test", "-c", "user.email=test@example.com",
                                 "commit", "--allow-empty", "-qm", "initial"]):
        subprocess.run([git, *args], cwd=source, check=True, capture_output=True)
    head = subprocess.run([git, "rev-parse", "HEAD"], cwd=source, check=True, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(plugins_cmd, "_resolve_git_executable", lambda: git)
    if msys:
        monkeypatch.setenv("MSYS_NO_PATHCONV", "1")
        monkeypatch.setenv("MSYS2_ARG_CONV_EXCL", "*")
    else:
        monkeypatch.delenv("MSYS_NO_PATHCONV", raising=False)
        monkeypatch.delenv("MSYS2_ARG_CONV_EXCL", raising=False)

    clone = tmp_path / "clone"
    assert plugins_cmd._clone_plugin_repo(clone, source.as_uri(), head if pinned else None) == head
    subprocess.run([git, "fetch", "origin"], cwd=clone, check=True, capture_output=True)
