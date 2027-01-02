"""#175964: /rollback in a chat whose cwd is a project subfolder must find the checkpoints its edits made.

Creation files a snapshot under the nearest project root (``CheckpointManager.get_working_dir_for_path``'s
marker walk); the reads looked up the bare chat cwd, so the (existing) checkpoint was reported as missing.
"""

import os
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

    @pytest.mark.parametrize("selection", [".", "sub2/.."])
    def test_restore_dot_from_the_subfolder_cwd_selects_that_folder_only(self, mgr, project, selection):
        root, sub, memo = project
        (sub / "sub2").mkdir()
        sibling = root / "other" / "keep.txt"
        sibling.parent.mkdir()
        sibling.write_text("sibling original\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        memo.write_text("edited\n", encoding="utf-8")
        sibling.write_text("sibling edited\n", encoding="utf-8")
        hash_ = mgr.list_checkpoints(str(sub))[0]["hash"]

        result = mgr.restore(str(sub), hash_, file_path=selection)

        assert result["success"] is True, result
        assert memo.read_text(encoding="utf-8") == "original\n"
        assert sibling.read_text(encoding="utf-8") == "sibling edited\n"  # never the project root

    def test_directory_selection_resolves_below_the_subfolder_cwd(self, mgr, project):
        _root, sub, memo = project
        nested = sub / "sub2"
        nested.mkdir()
        (nested / "a.txt").write_text("nested original\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        hash_ = mgr.list_checkpoints(str(sub))[0]["hash"]

        for selection in ("sub2", "pkg/sub2"):  # cwd-relative, and the root path /rollback diff prints
            (nested / "a.txt").write_text("nested edited\n", encoding="utf-8")
            result = mgr.restore(str(sub), hash_, file_path=selection)
            assert result["success"] is True, result
            assert (nested / "a.txt").read_text(encoding="utf-8") == "nested original\n"

    def test_restore_normalizes_windows_separators_to_gits_posix_names(self, mgr, project):
        _root, sub, memo = project
        _take_before_write(mgr, memo)
        memo.write_text("edited\n", encoding="utf-8")
        hash_ = mgr.list_checkpoints(str(sub))[0]["hash"]

        result = mgr.restore(str(sub), hash_, file_path="pkg\\memo.txt")

        assert result["success"] is True, result
        assert memo.read_text(encoding="utf-8") == "original\n"

    @pytest.mark.parametrize("selection", ["./note.txt", r".\note.txt"])
    def test_a_leading_dot_slash_keeps_the_selection_in_the_chat_folder(self, mgr, project, selection):
        root, sub, memo = project
        (root / "note.txt").write_text("root original\n", encoding="utf-8")
        (sub / "note.txt").write_text("sub original\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        (root / "note.txt").write_text("root edited\n", encoding="utf-8")
        (sub / "note.txt").write_text("sub edited\n", encoding="utf-8")

        result = mgr.restore(str(sub), mgr.list_checkpoints(str(sub))[0]["hash"],
                             file_path=selection)

        assert result["success"] is True, result
        assert (sub / "note.txt").read_text(encoding="utf-8") == "sub original\n"
        assert (root / "note.txt").read_text(encoding="utf-8") == "root edited\n"

    @pytest.mark.platforms("posix")
    def test_a_pathspec_magic_selection_is_never_rewritten(self, mgr, project):
        root, sub, memo = project
        literal = root / "notes\\v1.txt"
        literal.write_text("literal name\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        literal.write_text("edited\n", encoding="utf-8")

        result = mgr.restore(str(sub), mgr.list_checkpoints(str(sub))[0]["hash"],
                             file_path=":(literal)notes\\v1.txt")

        assert result["success"] is True, result
        assert literal.read_text(encoding="utf-8") == "literal name\n"

    @pytest.mark.platforms("posix")
    def test_root_restore_keeps_literal_backslash(self, mgr, project):
        root, _, memo = project
        literal = root / r"pkg\memo.txt"
        literal.write_text("saved", encoding="utf-8")
        _take_before_write(mgr, memo)
        literal.write_text("edited", encoding="utf-8")
        memo.write_text("keep", encoding="utf-8")
        result = mgr.restore(str(root), mgr.list_checkpoints(str(root))[0]["hash"], file_path=literal.name)
        assert result["success"], result
        assert (literal.read_text(encoding="utf-8"), memo.read_text(encoding="utf-8")) == ("saved", "keep")

    @pytest.mark.parametrize("prefix", ["", "app/"])
    @pytest.mark.parametrize("selection", ["page.txt", "*.txt", "./*.txt", "[1-2]/page.txt", ".", None])
    def test_glob_chars_in_subfolder_name_do_not_restore_sibling(self, mgr, project, prefix, selection):
        root, _, _ = project
        bracketed = root / f"{prefix}[1-2]"
        sibling = root / f"{prefix}1"
        bracketed.mkdir(parents=True)
        sibling.mkdir(parents=True)
        sel = f"{prefix}{selection}" if selection == "[1-2]/page.txt" else selection
        (bracketed / "page.txt").write_text("bracket orig\n", encoding="utf-8")
        (sibling / "page.txt").write_text("sibling orig\n", encoding="utf-8")
        _take_before_write(mgr, bracketed / "page.txt")
        (bracketed / "page.txt").write_text("bracket edited\n", encoding="utf-8")
        (sibling / "page.txt").write_text("sibling hand edit\n", encoding="utf-8")

        ref = mgr.list_checkpoints(str(bracketed))[0]["hash"]
        result = mgr.restore(str(bracketed), ref, file_path=sel, safe=sel is None)
        assert result["success"], result
        assert (bracketed / "page.txt").read_text(encoding="utf-8") == "bracket orig\n"
        assert (sibling / "page.txt").read_text(encoding="utf-8") == "sibling hand edit\n"

    @pytest.mark.parametrize("selection", ["a[12].txt", "./a[12].txt"])
    def test_exact_bracketed_filename_from_subfolder_does_not_glob_sibling(self, mgr, project, selection):
        _root, sub, memo = project
        bracket = sub / "a[12].txt"
        sibling = sub / "a1.txt"
        bracket.write_text("bracket orig\n", encoding="utf-8")
        sibling.write_text("a1 orig\n", encoding="utf-8")
        _take_before_write(mgr, memo)
        bracket.write_text("bracket edited\n", encoding="utf-8")
        sibling.write_text("a1 hand edit\n", encoding="utf-8")

        ref = mgr.list_checkpoints(str(sub))[0]["hash"]
        result = mgr.restore(str(sub), ref, file_path=selection)
        assert result["success"], result
        assert bracket.read_text(encoding="utf-8") == "bracket orig\n"
        assert sibling.read_text(encoding="utf-8") == "a1 hand edit\n"

    def test_ledger_empty_restore_from_subfolder_keeps_sibling_edits(self, mgr, project):
        root, sub, memo = project
        sibling = root / "other" / "b.txt"
        sibling.parent.mkdir()
        sibling.write_text("b orig\n", encoding="utf-8")
        mgr.ensure_checkpoint(str(root), reason="before terminal: rm -rf scratch")
        memo.write_text("sub edited\n", encoding="utf-8")
        sibling.write_text("USER HAND EDIT IN B\n", encoding="utf-8")

        result = mgr.restore(str(sub), mgr.list_checkpoints(str(sub))[0]["hash"], safe=True)
        assert result["success"], result
        assert memo.read_text(encoding="utf-8") == "original\n"
        assert sibling.read_text(encoding="utf-8") == "USER HAND EDIT IN B\n"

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


@pytest.mark.platforms("posix")
def test_diff_name_keeps_the_root_symlink_check(mgr, project, tmp_path):
    root, sub, memo = project
    _take_before_write(mgr, memo)
    target = tmp_path / "personal.txt"
    target.write_text("keep", encoding="utf-8")
    memo.unlink()
    memo.symlink_to(target)
    ref = mgr.list_checkpoints(str(root))[0]["hash"]
    assert not mgr.restore(str(root), ref, file_path="pkg/memo.txt")["success"]
    assert not mgr.restore(str(sub), ref, file_path="pkg/memo.txt")["success"]
    assert memo.is_symlink()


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
