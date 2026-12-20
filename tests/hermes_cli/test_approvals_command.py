"""Cross-surface contract for the persistent /approvals mode command."""
from types import SimpleNamespace

import pytest

from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS, SUBCOMMANDS, gateway_help_lines, resolve_command
from hermes_cli.commands_completion import SlashCommandCompleter
from hermes_cli.commands_platforms import telegram_bot_commands
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document


def _completions(text: str) -> set[str]:
    return {
        item.text
        for item in SlashCommandCompleter().get_completions(
            Document(text=text), CompleteEvent(completion_requested=True)
        )
    }


def test_approvals_registry_drives_help_menu_and_autocomplete():
    command = resolve_command("approvals")
    assert command is not None
    assert SUBCOMMANDS["/approvals"] == ["manual", "smart", "off", "preapproved"]
    assert "approvals" in GATEWAY_KNOWN_COMMANDS
    assert any("/approvals" in line for line in gateway_help_lines())
    assert "approvals" in {name for name, _ in telegram_bot_commands()}
    assert _completions("/approvals ") == {"manual", "smart", "off", "preapproved"}


def test_shared_command_refuses_managed_mode_override(tmp_path, monkeypatch):
    from hermes_cli import managed_scope
    from hermes_cli.approval_mode import run_approval_mode_command

    home = tmp_path / "home"
    managed = tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (managed / "config.yaml").write_text("approvals:\n  mode: manual\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()

    result = run_approval_mode_command("off")

    assert result.ok is False
    assert result.mode == "manual"
    assert result.changed is False
    assert "managed" in result.message.lower()
    assert not (home / "config.yaml").exists()



def test_managed_profile_leaves_preapproved_only_without_a_profile_write(tmp_path, monkeypatch):
    """A locked profile can enter the chat-local mode, so it must be able to leave it: choosing the mode the
    profile already enforces ends it with no write, while a real change stays refused by the managed scope."""
    from approval import gate, preapproved
    from hermes_cli import managed_scope
    from hermes_cli.approval_mode import run_approval_mode_command

    home, managed, key = tmp_path / "home", tmp_path / "managed", "test-managed-preapproved"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    (managed / "config.yaml").write_text("approvals:\n  mode: smart\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    try:
        assert run_approval_mode_command("preapproved", session_key=key).ok
        preapproved.refuse(key, kind="command", target="git push --force origin main")

        refused = run_approval_mode_command("manual", session_key=key)
        assert not refused.ok and preapproved.is_active(key), "a refused profile change must not end the mode"

        left = run_approval_mode_command("smart", session_key=key)
        assert left.ok and left.mode == "smart" and not preapproved.is_active(key)
        assert "Preapproved-only is off" in left.message and "git push --force origin main" in left.message
        assert not (home / "config.yaml").exists(), "leaving the chat-local mode wrote the profile"
    finally:
        preapproved.disable(key)
        managed_scope.invalidate_managed_cache()


def _cli_approvals(session_id, arg):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    CLICommandsMixin._handle_approvals_command(SimpleNamespace(session_id=session_id), f"/approvals {arg}")


@pytest.mark.parametrize(("session_id", "key"), [(None, "default"), ("", "default"), ("cli-session-1", "cli-session-1")])
def test_cli_preapproved_keys_the_mode_to_the_session_or_default(monkeypatch, session_id, key):
    """Classic CLI checks run under ``session_id`` (else ``default``): the mode must land on that same key."""
    from approval import context as approval_context
    from approval import gate, preapproved
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual"})
    try:
        _cli_approvals(session_id, "preapproved")
        assert preapproved.is_active(key)
    finally:
        preapproved.disable(key)


def test_cli_leaves_preapproved_via_manual_when_manual_is_pinned(tmp_path, monkeypatch, capsys):
    from approval import gate, preapproved
    from hermes_cli import managed_scope

    home, managed, key = tmp_path / "home", tmp_path / "managed", "cli-pinned-manual"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    (managed / "config.yaml").write_text("approvals:\n  mode: manual\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    try:
        _cli_approvals(key, "preapproved")
        assert preapproved.is_active(key)
        preapproved.refuse(key, kind="command", target="git push --force origin main")

        _cli_approvals(key, "manual")
        out = capsys.readouterr().out
        assert not preapproved.is_active(key)
        assert "Preapproved-only is off" in out and "git push --force origin main" in out
        assert not (home / "config.yaml").exists(), "leaving the chat-local mode wrote the profile"
    finally:
        preapproved.disable(key)
        managed_scope.invalidate_managed_cache()
