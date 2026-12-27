"""Tests for agent-settings copy in the interactive setup wizard."""

import pytest

from hermes_cli import setup as setup_mod
from hermes_cli.setup import setup_agent_settings




def test_setup_agent_settings_prefers_config_over_stale_env(tmp_path, monkeypatch, capsys):
    """Config.yaml wins even when a stale .env value disagrees.

    Regression guard for the bug where `.env HERMES_MAX_ITERATIONS=60`
    from an old `hermes setup` run shadowed `agent.max_turns: 500` in
    config.yaml. The wizard must now display the config value.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    config = {
        "agent": {"max_turns": 500},  # user bumped this in config.yaml
        "display": {"tool_progress": "all"},
        "compression": {"threshold": 0.50},
    }

    prompt_answers = iter(["500", "all", "0.5"])

    # Simulate stale .env value — the wizard must ignore this.
    monkeypatch.setattr(
        "hermes_cli.setup.get_env_value",
        lambda key: "60" if key == "HERMES_MAX_ITERATIONS" else "",
    )
    monkeypatch.setattr("hermes_cli.setup.prompt", lambda *args, **kwargs: next(prompt_answers))
    monkeypatch.setattr("hermes_cli.setup.prompt_choice", lambda *args, **kwargs: 4)
    monkeypatch.setattr("hermes_cli.setup.save_env_value", lambda *args, **kwargs: None)

    removed_keys: list[str] = []
    monkeypatch.setattr(
        "hermes_cli.setup.remove_env_value",
        lambda key: (removed_keys.append(key), True)[1],
    )
    monkeypatch.setattr("hermes_cli.setup.save_config", lambda *args, **kwargs: None)

    setup_agent_settings(config)

    out = capsys.readouterr().out
    # Config value wins
    assert "Press Enter to keep 500." in out
    assert "Press Enter to keep 60." not in out
    # And the stale .env entry gets cleaned up
    assert "HERMES_MAX_ITERATIONS" in removed_keys


def _run_section(tmp_path, monkeypatch, stored: str, pick) -> str:
    """Run ``hermes setup agent`` on a real config.yaml, answering 150 max iterations and handing the
    approval menu to ``pick(default)``. Returns the mode the terminal guard enforces afterwards."""
    from approval.context import _get_approval_mode
    from hermes_cli.config import load_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"agent:\n  max_turns: 90\n{stored}", encoding="utf-8")
    answers = iter(["150", "", "0.5"])
    monkeypatch.setattr(setup_mod, "prompt", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(setup_mod, "prompt_choice", lambda question, choices, default=0, **kwargs: pick(default))
    try:
        setup_mod._run_setup_section(load_config(), "agent")
    except setup_mod._SetupCancelled:
        pass
    assert load_config()["agent"]["max_turns"] == 150, "earlier answers in the section survive"
    return _get_approval_mode()


def _escape(default):
    raise setup_mod._SetupCancelled()


@pytest.mark.parametrize("pick", [lambda default: default, _escape], ids=["enter", "escape"])
@pytest.mark.parametrize(("stored", "effective"), [
    ("approvals:\n  mode: manual\n", "manual"),
    ("approvals:\n  mode: off\n", "off"),  # bare YAML off parses as False
    ("approvals:\n  mode: auto\n", "manual"),  # unsupported: the guard falls back to manual
    ("", "smart"),
])
def test_agent_settings_enter_and_escape_keep_the_enforced_approval_mode(
        tmp_path, monkeypatch, stored, effective, pick):
    assert _run_section(tmp_path, monkeypatch, stored, pick) == effective


@pytest.mark.parametrize("managed", [False, True])
def test_agent_settings_reports_only_an_approval_mode_that_took_effect(tmp_path, monkeypatch, capsys, managed):
    if managed:
        scope = tmp_path / "managed"
        scope.mkdir()
        (scope / "config.yaml").write_text("approvals:\n  mode: manual\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(scope))
    enforced = _run_section(tmp_path, monkeypatch, "approvals:\n  mode: manual\n", lambda default: 2)
    out = capsys.readouterr().out
    assert enforced == ("manual" if managed else "off")
    assert ("Approval mode set to: off" in out) is not managed
    assert ("Approval checks are disabled" in out) is not managed
