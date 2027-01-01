"""A whole-folder rollback leaves the files the user's own git settings ignore alone."""

import subprocess

import pytest

from agent.checkpoints.manager import CheckpointManager


@pytest.mark.parametrize("ledger", [False, True], ids=["all", "safe"])
@pytest.mark.parametrize("subdir", ["", "pkg"])
def test_rollback_keeps_files_the_users_git_config_ignores(tmp_path, monkeypatch, ledger, subdir):
    home, repo = tmp_path / "home", tmp_path / "repo"
    proj = repo / subdir
    home.mkdir()
    proj.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "config", "--global", "core.excludesFile", str(home / ".gitignore")], check=True)

    names = ["app.py", "notes.local", "keys.secret", "forced.secret", "keep.secret"]
    for name in names:
        (proj / name).write_text("old")
    (proj / ".gitignore").write_text("!keep.secret\n")
    subprocess.run(["git", "-C", str(proj), "add", "-f", "forced.secret"], check=True)
    mgr = CheckpointManager(enabled=True)
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(proj))
    commit = mgr.list_checkpoints(str(proj))[0]["hash"]

    # The rules arrive after the snapshot, so it holds every file.
    (repo / ".git" / "info" / "exclude").write_text(f"/{subdir + '/' if subdir else ''}notes.local\n")
    (home / ".gitignore").write_text("*.secret\n")
    for name in names:
        (proj / name).write_text("new")
        if ledger:
            mgr.record_agent_write(str(proj / name))
    assert mgr.restore(str(proj), commit, safe=ledger)["success"]

    # Tracked and re-included files are not ignored, so they roll back like any other.
    assert {name: (proj / name).read_text() for name in names} == {
        "app.py": "old", "notes.local": "new", "keys.secret": "new", "forced.secret": "old", "keep.secret": "old"}
    # Asked for by name, the file is still restorable.
    assert mgr.restore(str(proj), commit, file_path="notes.local")["success"]
    assert (proj / "notes.local").read_text() == "old"


@pytest.mark.parametrize("ledger", [False, True], ids=["all", "safe"])
@pytest.mark.parametrize("rule, expected", [("/scratch/", "old"), ("*.*", "new")], ids=["folder", "every-file"])
def test_rollback_works_inside_a_repository_that_ignores_the_project(tmp_path, monkeypatch, ledger, rule, expected):
    """An outer repository that ignores the project's folder has no say over the files in it, and ignoring
    every file leaves nothing to restore, which is not an error."""
    proj = tmp_path / "outer" / "scratch"
    proj.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    subprocess.run(["git", "init", "-q", str(proj.parent)], check=True)
    (proj.parent / ".git" / "info" / "exclude").write_text(f"{rule}\n")
    (proj / "app.py").write_text("old")
    mgr = CheckpointManager(enabled=True)
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(proj))
    (proj / "app.py").write_text("new")
    if ledger:
        mgr.record_agent_write(str(proj / "app.py"))
    result = mgr.restore(str(proj), mgr.list_checkpoints(str(proj))[0]["hash"], safe=ledger)
    assert result["success"], result
    assert (proj / "app.py").read_text() == expected


def test_a_subfolder_rollback_stays_in_the_subfolder_and_keeps_ignored_files(tmp_path, monkeypatch):
    repo, pkg = tmp_path / "repo", tmp_path / "repo" / "pkg"
    pkg.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".git" / "info" / "exclude").write_text("*.local\n")
    files = [repo / "top.py", pkg / "app.py", pkg / "notes.local"]
    for file in files:
        file.write_text("old")
    mgr = CheckpointManager(enabled=True)
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(repo))
    for file in files:
        file.write_text("new")
    result = mgr.restore(str(pkg), mgr.list_checkpoints(str(repo))[0]["hash"], safe=True)
    assert result["success"], result
    assert [file.read_text() for file in files] == ["new", "old", "new"]
