"""Tests for CLI /status command behavior."""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from cli import HermesCLI
from agent.i18n import t


def _make_cli():
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.config = {}
    cli_obj.console = MagicMock()
    cli_obj.agent = None
    cli_obj.conversation_history = []
    cli_obj.session_id = "session-123"
    cli_obj._pending_input = MagicMock()
    cli_obj._status_bar_visible = True
    cli_obj.model = "openai/gpt-5.4"
    cli_obj.provider = "openai"
    cli_obj.session_start = datetime(2026, 4, 9, 19, 24)
    cli_obj._agent_running = False
    cli_obj._session_db = MagicMock()
    cli_obj._session_db.get_session.return_value = None
    return cli_obj








def test_process_command_status_prints_proxy_status_when_egress_is_enabled(monkeypatch):
    cli_obj = _make_cli()
    monkeypatch.setattr("hermes_cli.proxy_cli.load_config", lambda: {"proxy": {"enabled": True}})
    monkeypatch.setattr(
        "hermes_cli.proxy_cli.format_status_text",
        lambda: "Egress proxy status\nEnabled: no",
    )

    assert cli_obj.process_command("/status") is True

    cli_obj.console.print.assert_called()
    printed = "\n".join(str(call.args[0]) for call in cli_obj.console.print.call_args_list)
    assert "Egress proxy status" in printed




def test_status_prefix_prefers_status_command_over_statusbar_toggle():
    cli_obj = _make_cli()

    with patch.object(cli_obj, "_show_session_status") as mock_status:
        assert cli_obj.process_command("/sta") is True

    mock_status.assert_called_once_with()
    assert cli_obj._status_bar_visible is True


def test_show_session_status_prints_gateway_style_summary():
    cli_obj = _make_cli()
    cli_obj.agent = SimpleNamespace(
        session_total_tokens=321,
        session_api_calls=4,
    )
    cli_obj._session_db.get_session.return_value = {
        "title": "My titled session",
        "started_at": 1775791440,
    }

    with patch("hermes_constants.display_hermes_home", return_value="~/.hermes"):
        cli_obj._show_session_status()

    printed = "\n".join(str(call.args[0]) for call in cli_obj.console.print.call_args_list)
    assert t("cli.session.status_title") in printed
    assert "Session ID: session-123" in printed
    assert "Path: ~/.hermes" in printed
    assert "Title: My titled session" in printed
    assert "Model: openai/gpt-5.4 (openai)" in printed
    assert "Tokens: 321" in printed
    assert "Agent Running: No" in printed
    _, kwargs = cli_obj.console.print.call_args
    assert kwargs.get("highlight") is False
    assert kwargs.get("markup") is False




def test_profile_command_reports_custom_root_profile(monkeypatch, tmp_path, capsys):
    """Profile detection works for custom-root deployments (not under ~/.hermes)."""
    cli_obj = _make_cli()
    profile_home = tmp_path / "profiles" / "coder"

    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "unrelated-home")

    cli_obj._handle_profile_command("/profile")

    out = capsys.readouterr().out
    assert "Profile: coder" in out
    assert f"Home:    {profile_home}" in out


def test_profile_command_forwards_roster_argument(monkeypatch, tmp_path, capsys):
    """A typed argument reaches the executor: `--list` prints the roster, not the active profile."""
    cli_obj = _make_cli()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr("hermes_cli.profiles.list_profiles", lambda **_kw: [
        SimpleNamespace(name="default", model="cheap-ai-fallback", provider=None,
                        is_default=True, path=tmp_path / "default", display_name=""),
        SimpleNamespace(name="coder", model="qwen3.8-flash", provider=None,
                        is_default=False, path=tmp_path / "coder", display_name=""),
    ])

    cli_obj._handle_profile_command("/profile --list")

    out = capsys.readouterr().out
    assert "Profiles (2)" in out
    assert "coder" in out
    assert "hermes -p <name>" in out
