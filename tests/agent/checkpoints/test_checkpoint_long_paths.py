"""Checkpoints of a project with a path past Windows MAX_PATH (260 chars)."""
import os

import pytest

from agent.checkpoints import manager as cm


def _write_long(path, text):
    """Create *path* even where the process is not long-path aware."""
    raw = "\\\\?\\" + os.path.abspath(path)
    os.makedirs(os.path.dirname(raw), exist_ok=True)
    with open(raw, "w", encoding="utf-8") as handle:
        handle.write(text)


def _deep_dirs(work, dir_chars):
    """Directory segments taking ``work`` to exactly ``dir_chars`` characters."""
    left = dir_chars - len(str(work))
    if left < 2:
        pytest.skip("the temp root is already longer than the directory this case needs")
    segments = []
    while left:
        size = min(left - 1, 40)
        if left - (size + 1) == 1:  # one character can't hold a separator and a name
            size -= 1
        segments.append("d" * size)
        left -= size + 1
    return segments


# Without core.longpaths, git skips a directory whose own path is past MAX_PATH
# (the checkpoint "succeeds" without it), and fails ``add -A`` outright with
# "unable to stat ... Filename too long" when only the file name crosses it.
@pytest.mark.platforms("windows")
@pytest.mark.parametrize("root_name", ["w", "workspace-with-a-longer-name"])
@pytest.mark.parametrize("dir_chars, name_chars", [(300, 20), (230, 60)],
                         ids=["directory-past-limit", "file-name-past-limit"])
def test_first_checkpoint_captures_a_path_past_max_path(tmp_path, dir_chars, name_chars, root_name):
    work = tmp_path / root_name
    work.mkdir()
    (work / "short.txt").write_text("short\n", encoding="utf-8")
    segments = _deep_dirs(work, dir_chars)
    name = "f" * (name_chars - 4) + ".txt"
    deep = work.joinpath(*segments, name)
    assert len(str(deep.parent)) == dir_chars
    assert len(str(deep)) == dir_chars + 1 + name_chars > 260
    _write_long(deep, "deep\n")

    mgr = cm.CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(str(work), "baseline")

    checkpoints = mgr.list_checkpoints(str(work))
    assert checkpoints
    ok, tree, err = cm._run_git(["ls-tree", "-r", "--name-only", checkpoints[0]["hash"]],
                                cm._store_path(), str(work))
    assert ok, err
    assert "/".join([*segments, name]) in tree.splitlines()


@pytest.mark.platforms("windows")
def test_long_paths_entry_keeps_inherited_command_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "Inherited")

    env = cm._git_env(cm._store_path(), str(tmp_path))

    assert env["GIT_CONFIG_COUNT"] == "2"
    assert (env["GIT_CONFIG_KEY_0"], env["GIT_CONFIG_VALUE_0"]) == ("user.name", "Inherited")
    assert (env["GIT_CONFIG_KEY_1"], env["GIT_CONFIG_VALUE_1"]) == ("core.longpaths", "true")
