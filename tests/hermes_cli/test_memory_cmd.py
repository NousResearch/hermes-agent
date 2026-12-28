"""Tests for the ``hermes memory`` CLI subcommand."""

import argparse
import os
import sys
from pathlib import Path

import pytest
import hermes_yaml as yaml

from hermes_cli.memory_cmd import memory_command
from hermes_cli.subcommands.memory import build_memory_parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_memory_cli(monkeypatch, argv, memory_entries=None, user_entries=None):
    """Run ``hermes memory ...`` with a fake on-disk store and return stdout."""
    import hermes_cli.main as main_mod
    import tools.memory_tool as mem_mod

    memory_entries = list(memory_entries or [])
    user_entries = list(user_entries or [])

    class FakeStore:
        def __init__(self, **_kw):
            self.memory_entries = list(memory_entries)
            self.user_entries = list(user_entries)
            self.memory_char_limit = 2200
            self.user_char_limit = 1375

        def load_from_disk(self):
            pass

        def _entries_for(self, target):
            return self.user_entries if target == "user" else self.memory_entries

        def _char_count(self, target):
            entries = self._entries_for(target)
            if not entries:
                return 0
            return len("\n§\n".join(entries))

        def _char_limit(self, target):
            return self.user_char_limit if target == "user" else self.memory_char_limit

    monkeypatch.setattr(mem_mod, "load_on_disk_store", FakeStore)
    monkeypatch.setattr(sys, "argv", ["hermes"] + argv)
    main_mod.main()


def _delete_from_disk(monkeypatch, entries, *args):
    """Run ``hermes memory delete memory ...`` on the real store."""
    import hermes_cli.main as main_mod

    memory_file = Path(os.environ["HERMES_HOME"]) / "memories" / "MEMORY.md"
    memory_file.write_text("\n§\n".join(entries), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["hermes", "memory", "delete", "memory", *args])
    main_mod.main()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["setup", "status", "off", "reset"])
def test_provider_actions_route_to_provider_handler(action):
    """Existing provider actions retain the provider command handler."""
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")

    def provider_handler(args):
        return args

    build_memory_parser(subparsers, cmd_memory=provider_handler)

    args = parser.parse_args(["memory", action])
    assert args.memory_command == action
    assert args.func is provider_handler


@pytest.mark.parametrize(
    "argv",
    [
        ["list"],
        ["show", "memory"],
        ["delete", "user", "timezone", "-y"],
    ],
)
def test_review_actions_route_to_review_handler(argv):
    """Review actions use the on-disk memory review command handler."""
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    build_memory_parser(subparsers, cmd_memory=lambda args: args)

    args = parser.parse_args(["memory", *argv])
    assert args.memory_command == argv[0]
    assert args.func is memory_command


def test_memory_list_empty(monkeypatch, capsys):
    """Both stores empty shows (empty) for each."""
    _run_memory_cli(monkeypatch, ["memory", "list"])
    out = capsys.readouterr().out
    assert out.count("(empty)") == 2
    assert "MEMORY (agent notes)" in out
    assert "USER (user profile)" in out


def test_memory_list_populated(monkeypatch, capsys):
    """Populated stores show numbered entries with usage stats."""
    _run_memory_cli(
        monkeypatch,
        ["memory", "list"],
        memory_entries=["Docker needs --platform=linux/amd64", "Project uses pytest"],
        user_entries=["Prefers dark themes"],
    )
    out = capsys.readouterr().out
    assert "Docker needs" in out
    assert "Project uses pytest" in out
    assert "Prefers dark themes" in out
    assert "2 entries" in out
    assert "1 entries" in out


def test_memory_list_honors_configured_limits(monkeypatch, capsys):
    """The real on-disk store uses configured limits for reads and mutations."""
    import hermes_cli.main as main_mod

    hermes_home = Path(os.environ["HERMES_HOME"])
    memory_dir = hermes_home / "memories"
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({
            "memory": {
                "memory_char_limit": 17,
                "user_char_limit": 11,
            }
        }),
        encoding="utf-8",
    )
    (memory_dir / "MEMORY.md").write_text("remember me", encoding="utf-8")
    (memory_dir / "USER.md").write_text("likes tea", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["hermes", "memory", "list"])

    main_mod.main()

    out = capsys.readouterr().out
    assert "11/17 chars" in out
    assert "9/11 chars" in out

    monkeypatch.setattr(
        sys,
        "argv",
        ["hermes", "memory", "delete", "memory", "remember", "--yes"],
    )
    main_mod.main()

    out = capsys.readouterr().out
    assert "Deleted. 0% — 0/17 chars" in out
    assert (memory_dir / "MEMORY.md").read_text(encoding="utf-8") == ""

    monkeypatch.setattr(
        sys,
        "argv",
        ["hermes", "memory", "delete", "user", "likes", "--yes"],
    )
    main_mod.main()

    out = capsys.readouterr().out
    assert "Deleted. 0% — 0/11 chars" in out
    assert (memory_dir / "USER.md").read_text(encoding="utf-8") == ""


def test_memory_show_memory(monkeypatch, capsys):
    """``hermes memory show memory`` displays full entries."""
    _run_memory_cli(
        monkeypatch,
        ["memory", "show", "memory"],
        memory_entries=["Line one\nLine two"],
    )
    out = capsys.readouterr().out
    assert "Line one" in out
    assert "Line two" in out
    assert "[1]" in out


def test_memory_show_user(monkeypatch, capsys):
    """``hermes memory show user`` displays user profile entries."""
    _run_memory_cli(
        monkeypatch,
        ["memory", "show", "user"],
        user_entries=["Senior engineer, 8 years Python"],
    )
    out = capsys.readouterr().out
    assert "Senior engineer" in out
    assert "USER (user profile)" in out


DOCKER = "Docker needs --platform=linux/amd64"
PYTEST = "Project uses pytest"


def _memory_text():
    return (Path(os.environ["HERMES_HOME"]) / "memories" / "MEMORY.md").read_text(encoding="utf-8")


def test_memory_delete_success(monkeypatch, capsys):
    """Confirming removes the matching entry and keeps the others."""
    monkeypatch.setattr("builtins.input", lambda _: "y")
    _delete_from_disk(monkeypatch, [DOCKER, PYTEST], "Docker")
    assert "Deleted" in capsys.readouterr().out
    assert _memory_text() == PYTEST


def test_memory_delete_with_yes_flag(monkeypatch, capsys):
    """``--yes`` skips the confirmation prompt."""
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("prompted despite --yes"))
    _delete_from_disk(monkeypatch, [DOCKER], "Docker", "--yes")
    assert "Deleted" in capsys.readouterr().out
    assert _memory_text() == ""


def test_memory_delete_no_match(monkeypatch, capsys):
    """Non-matching substring exits with an error and deletes nothing."""
    with pytest.raises(SystemExit) as exc_info:
        _delete_from_disk(monkeypatch, [DOCKER], "nonexistent", "--yes")
    assert exc_info.value.code == 1
    assert "nonexistent" in capsys.readouterr().out
    assert _memory_text() == DOCKER


def test_memory_delete_cancelled(monkeypatch, capsys):
    """User declining confirmation cancels the delete."""
    monkeypatch.setattr("builtins.input", lambda _: "n")
    _delete_from_disk(monkeypatch, [DOCKER], "Docker")
    assert "Cancelled" in capsys.readouterr().out
    assert _memory_text() == DOCKER


def test_memory_delete_prefers_the_exact_entry(monkeypatch, capsys):
    """An entry equal to the text wins over a longer one that contains it."""
    _delete_from_disk(monkeypatch, ["run tests pass first", "test"], "test", "--yes")
    assert "Deleted" in capsys.readouterr().out
    assert _memory_text() == "run tests pass first"


def test_memory_delete_ambiguous(monkeypatch, capsys):
    """Text found in several entries lists them and deletes nothing."""
    entries = ["tests pass on Linux", "tests fail on Windows"]
    with pytest.raises(SystemExit) as exc_info:
        _delete_from_disk(monkeypatch, entries, "tests", "--yes")
    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert "Multiple entries matched" in out
    assert all(entry in out for entry in entries)
    assert _memory_text() == "\n§\n".join(entries)


def test_memory_delete_keeps_an_entry_replaced_during_confirmation(monkeypatch, capsys):
    """Only the entry shown in the preview may be deleted."""
    replacement = "Docker needs --platform=linux/arm64"

    def replace_then_confirm(_):
        path = Path(os.environ["HERMES_HOME"]) / "memories" / "MEMORY.md"
        path.write_text(replacement, encoding="utf-8")
        return "y"

    monkeypatch.setattr("builtins.input", replace_then_confirm)
    with pytest.raises(SystemExit) as exc_info:
        _delete_from_disk(monkeypatch, [DOCKER], "Docker")
    assert exc_info.value.code == 1
    assert "Deleted" not in capsys.readouterr().out
    assert _memory_text() == replacement
