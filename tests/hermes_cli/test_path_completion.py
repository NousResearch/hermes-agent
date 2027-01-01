"""Tests for file path autocomplete in the CLI completer."""

import os
from unittest.mock import MagicMock

import pytest
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import to_plain_text

from hermes_cli.commands_completion import SlashCommandCompleter, _file_size_label


def _display_names(completions):
    """Extract plain-text display names from a list of Completion objects."""
    return [to_plain_text(c.display) for c in completions]


def _display_metas(completions):
    """Extract plain-text display_meta from a list of Completion objects."""
    return [to_plain_text(c.display_meta) if c.display_meta else "" for c in completions]


@pytest.fixture
def completer():
    return SlashCommandCompleter()


class TestExtractPathWord:
    def test_relative_path(self):
        assert SlashCommandCompleter._extract_path_word("look at ./src/main.py") == "./src/main.py"





class TestPathCompletions:
    def test_lists_current_directory(self, tmp_path):
        (tmp_path / "file_a.py").touch()
        (tmp_path / "file_b.txt").touch()
        (tmp_path / "subdir").mkdir()

        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            completions = list(SlashCommandCompleter._path_completions("./"))
            names = _display_names(completions)
            assert "file_a.py" in names
            assert "file_b.txt" in names
            assert "subdir/" in names
        finally:
            os.chdir(old_cwd)


    def test_directories_have_trailing_slash(self, tmp_path):
        (tmp_path / "mydir").mkdir()
        (tmp_path / "myfile.txt").touch()

        completions = list(SlashCommandCompleter._path_completions(f"{tmp_path}/"))
        names = _display_names(completions)
        metas = _display_metas(completions)
        assert "mydir/" in names
        idx = names.index("mydir/")
        assert metas[idx] == "dir"






class TestIntegration:
    """Test the completer produces path completions via the prompt_toolkit API."""

    def test_slash_commands_still_work(self, completer):
        doc = Document("/hel", cursor_position=4)
        event = MagicMock()
        completions = list(completer.get_completions(doc, event))
        names = _display_names(completions)
        assert "/help" in names

    def test_path_completion_triggers_on_dot_slash(self, completer, tmp_path):
        (tmp_path / "test.py").touch()
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            doc = Document("edit ./te", cursor_position=9)
            event = MagicMock()
            completions = list(completer.get_completions(doc, event))
            names = _display_names(completions)
            assert "test.py" in names
        finally:
            os.chdir(old_cwd)


    def test_url_does_not_touch_filesystem(self, completer, monkeypatch):
        # Regression for laggy typing: a URL token contains "/", so before the
        # scheme guard it reached _path_completions and called os.listdir on
        # every keystroke. Assert no completions AND that the filesystem is
        # never touched while a URL is under the cursor.
        import hermes_cli.commands_completion as commands_mod

        def _fail(*_args, **_kwargs):
            raise AssertionError("os.listdir must not run for a URL token")

        monkeypatch.setattr(commands_mod.os, "listdir", _fail)

        text = "open https://paste.rs/abc"
        doc = Document(text, cursor_position=len(text))
        event = MagicMock()
        assert list(completer.get_completions(doc, event)) == []


class TestFileSizeLabel:


    def test_nonexistent(self):
        assert _file_size_label("/nonexistent_xyz") == ""


class TestGetProjectFilesWindowsCrossMount:
    """_get_project_files() should skip paths on a different Windows mount.

    Regression for #31915 — typing ``@`` used to crash prompt_toolkit when
    rg/fd returned a cross-drive or UNC/device path because os.path.relpath
    raises ValueError. Simulated on any platform so CI catches it.
    """

    @staticmethod
    def _install_cross_mount_fakes(monkeypatch, bad_path, neighbor=None):
        import hermes_cli.commands_completion as commands_mod

        class FakeProc:
            returncode = 0
            stdout = bad_path + (f"\n{neighbor}" if neighbor else "") + "\n"
            stderr = ""

        monkeypatch.setattr(commands_mod.shutil, "which", lambda name: "/fake/rg" if name == "rg" else None)
        monkeypatch.setattr(commands_mod.subprocess, "run", lambda *a, **kw: FakeProc())

        original_relpath = os.path.relpath
        original_isabs = os.path.isabs

        def patched_relpath(path, start=None):
            if path == bad_path:
                raise ValueError("path is on mount 'X:', start on mount 'Y:'")
            return original_relpath(path, start) if start is not None else original_relpath(path)

        monkeypatch.setattr(os.path, "relpath", patched_relpath)
        monkeypatch.setattr(
            os.path, "isabs", lambda p: p == bad_path or original_isabs(p)
        )

    def test_cross_drive_path_is_skipped(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        cwd = os.getcwd()
        neighbor = os.path.join(cwd, "real.txt")
        cross_drive_path = "D:\\other\\file.txt" if os.sep != "/" else "/mnt/other/file.txt"
        self._install_cross_mount_fakes(monkeypatch, cross_drive_path, neighbor)
        files = SlashCommandCompleter()._get_project_files()
        assert cross_drive_path not in files
        assert "real.txt" in files

    def test_unc_device_path_is_skipped(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        cwd = os.getcwd()
        neighbor = os.path.join(cwd, "real.txt")
        unc_device_path = "\\\\.\\nul"
        self._install_cross_mount_fakes(monkeypatch, unc_device_path, neighbor)
        files = SlashCommandCompleter()._get_project_files()
        assert unc_device_path not in files
        assert "real.txt" in files


class TestExplicitAtPathCrossMount:
    """@file:/@folder: listings keep a usable cross-drive path and skip the rest."""

    @pytest.mark.parametrize("prefix,want_dir", (("@file:", False), ("@folder:", True)))
    def test_cross_drive_entry_keeps_later_neighbor(self, monkeypatch, tmp_path, prefix, want_dir):
        bad_name = "across.txt" if not want_dir else "across"
        good_name = "zebra.txt" if not want_dir else "zebra"
        if want_dir:
            (tmp_path / bad_name).mkdir()
            (tmp_path / good_name).mkdir()
        else:
            (tmp_path / bad_name).write_text("x")
            (tmp_path / good_name).write_text("y")
        search_dir = str(tmp_path)
        original_relpath = os.path.relpath

        def patched_relpath(path, start=None):
            if os.path.basename(str(path)) == bad_name:
                raise ValueError("path is on mount 'X:', start on mount 'Y:'")
            return original_relpath(path, start) if start is not None else original_relpath(path)

        monkeypatch.setattr(os.path, "relpath", patched_relpath)
        completer = SlashCommandCompleter()
        completions = list(completer._context_completions(f"{prefix}{search_dir}/"))
        texts = [c.text for c in completions]
        names = _display_names(completions)
        assert any(bad_name in name for name in names)
        assert any(good_name in name for name in names)
        bad_texts = [text for text in texts if bad_name in text]
        good_texts = [text for text in texts if good_name in text]
        assert bad_texts and good_texts
        assert all(text.startswith(prefix) for text in bad_texts + good_texts)
        assert all(os.path.isabs(text[len(prefix):].rstrip("/")) for text in bad_texts)
