"""#175964: /rollback in a chat whose cwd is a project subfolder must find the checkpoints its edits made.

Creation files a snapshot under the nearest project root (``CheckpointManager.get_working_dir_for_path``'s
marker walk); the reads looked up the bare chat cwd, so the (existing) checkpoint was reported as missing.
"""

from types import SimpleNamespace

import pytest

from agent.checkpoints.manager import CheckpointManager
from hermes_cli.cli_commands_mixin import CLICommandsMixin


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)  # project marker
    sub = root / "pkg"
    sub.mkdir()
    memo = sub / "memo.txt"
    memo.write_text("original\n", encoding="utf-8")
    return root, sub, memo


@pytest.fixture()
def mgr():
    return CheckpointManager(enabled=True)


def _take_before_write(mgr, path):
    """The writer's call: ``agent/tool_executor.py`` checkpoints the marker-walked root of the path."""
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(path)), "before write_file") is True


class TestSubfolderCwdReadsTheProject:
    def test_list_from_the_subfolder_cwd_returns_the_checkpoint(self, mgr, project):
        root, sub, memo = project
        _take_before_write(mgr, memo)
        memo.write_text("edited\n", encoding="utf-8")

        listed = mgr.list_checkpoints(str(sub))
        assert [c["reason"] for c in listed] == ["before write_file"]
        # The top-level project still lists the same one: no second project was registered.
        assert [c["hash"] for c in mgr.list_checkpoints(str(root))] == [listed[0]["hash"]]

    def test_restore_from_the_subfolder_cwd_undoes_the_edit(self, mgr, project):
        _root, sub, memo = project
        _take_before_write(mgr, memo)
        memo.write_text("edited\n", encoding="utf-8")

        result = mgr.restore(str(sub), mgr.list_checkpoints(str(sub))[0]["hash"])

        assert result["success"] is True, result
        assert memo.read_text(encoding="utf-8") == "original\n"

    def test_file_scoped_restore_from_the_subfolder_cwd_resolves_it_against_the_cwd(self, mgr, project):
        root, sub, memo = project
        (root / "top.txt").write_text("top\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        memo.write_text("edited\n", encoding="utf-8")

        result = mgr.restore(str(sub), mgr.list_checkpoints(str(sub))[0]["hash"], file_path="memo.txt")

        assert result["success"] is True, result
        assert memo.read_text(encoding="utf-8") == "original\n"

    def test_restore_accepts_the_path_rollback_diff_prints(self, mgr, project):
        _root, sub, memo = project
        _take_before_write(mgr, memo)
        memo.write_text("edited\n", encoding="utf-8")
        hash_ = mgr.list_checkpoints(str(sub))[0]["hash"]

        diff = mgr.diff(str(sub), hash_)
        assert "pkg/memo.txt" in diff["diff"], diff  # root-relative, the path the user copies

        result = mgr.restore(str(sub), hash_, file_path="pkg/memo.txt")

        assert result["success"] is True, result
        assert memo.read_text(encoding="utf-8") == "original\n"

    def test_a_diff_printed_root_name_wins_over_the_same_name_in_the_chat_folder(self, mgr, project):
        root, sub, memo = project
        (root / "note.txt").write_text("root original\n", encoding="utf-8")
        (sub / "note.txt").write_text("sub original\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        (root / "note.txt").write_text("root edited\n", encoding="utf-8")
        (sub / "note.txt").write_text("sub edited\n", encoding="utf-8")
        hash_ = mgr.list_checkpoints(str(sub))[0]["hash"]

        assert "pkg/note.txt" in mgr.diff(str(sub), hash_)["diff"]
        result = mgr.restore(str(sub), hash_, file_path="note.txt")  # the root file's diff path

        assert result["success"] is True, result
        assert (root / "note.txt").read_text(encoding="utf-8") == "root original\n"
        assert (sub / "note.txt").read_text(encoding="utf-8") == "sub edited\n"

    def test_a_subfolder_cwd_does_not_see_another_project(self, mgr, project, tmp_path):
        _root, sub, memo = project
        other = tmp_path / "other" / "pkg"
        other.mkdir(parents=True)
        (tmp_path / "other" / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        (other / "b.txt").write_text("b\n", encoding="utf-8")
        _take_before_write(mgr, other / "b.txt")
        _take_before_write(mgr, memo)

        assert [c["reason"] for c in mgr.list_checkpoints(str(sub))] == ["before write_file"]
        assert mgr.list_checkpoints(str(other))[0]["reason"] == "before write_file"
        assert mgr.list_checkpoints(str(other))[0]["hash"] != mgr.list_checkpoints(str(sub))[0]["hash"]


class _RollbackCLI(CLICommandsMixin):
    """Only what /rollback touches: an in-process manager, no gateway connection."""

    _gateway_session_open = False

    def __init__(self, mgr):
        self.agent = SimpleNamespace(_checkpoint_mgr=mgr)
        self.conversation_history = []

    @staticmethod
    def _resolve_checkpoint_ref(ref, checkpoints):
        return checkpoints[int(ref) - 1]["hash"]


def test_cli_rollback_lists_and_restores_from_the_subfolder_cwd(mgr, project, monkeypatch, capsys):
    _root, sub, memo = project
    _take_before_write(mgr, memo)
    memo.write_text("edited\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(sub))
    cli = _RollbackCLI(mgr)

    cli._handle_rollback_command("/rollback")
    listed = capsys.readouterr().out
    assert "before write_file" in listed, listed

    cli._handle_rollback_command("/rollback 1")
    assert "Restored to" in capsys.readouterr().out
    assert memo.read_text(encoding="utf-8") == "original\n"
