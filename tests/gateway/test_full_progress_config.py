"""Full mode remains opt-in on chat surfaces and compatible with the classic CLI."""
import pytest
import hermes_yaml as yaml

from gateway.display_config import resolve_tool_progress
from tests.gateway.test_verbose_command import _make_event, _make_runner


def test_full_display_precedence():
    cfg = {"display": {"tool_progress": "full", "platforms": {"slack": {"tool_progress": "off"}}}}
    assert resolve_tool_progress(cfg, "telegram") == ("full", True)
    assert resolve_tool_progress(cfg, "slack") == ("off", True)
    assert resolve_tool_progress({"display": {"platforms": {"telegram": {"tool_progress": "full"}}}}, "telegram") == ("full", True)
    assert resolve_tool_progress({"display": {"tool_progress": "log"}}, "telegram") == ("log", True)


@pytest.mark.asyncio
async def test_verbose_full_persists_only_current_platform(tmp_path, monkeypatch):
    from gateway import run
    path = tmp_path / "config.yaml"
    path.write_text("display:\n  tool_progress_command: true\n  tool_progress: all\n")
    monkeypatch.setattr(run, "_hermes_home", tmp_path)
    result = await _make_runner()._handle_verbose_command(_make_event("/verbose full"))
    assert "**FULL**" in result
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    assert cfg["display"]["tool_progress"] == "all"
    assert cfg["display"]["platforms"]["telegram"]["tool_progress"] == "full"


def test_classic_cli_maps_shared_full_to_all():
    from tests.hermes_cli.test_cli_init import _make_cli
    assert _make_cli(config_overrides={"display": {"tool_progress": "full"}}).tool_progress_mode == "all"


def test_setup_accepts_full(tmp_path, monkeypatch):
    from hermes_cli import setup
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    answers = iter(["500", "full", "0.5"])
    monkeypatch.setattr(setup, "prompt", lambda *a, **k: next(answers))
    monkeypatch.setattr(setup, "prompt_choice", lambda *a, **k: 4)
    monkeypatch.setattr(setup, "get_env_value", lambda *a: "")
    monkeypatch.setattr(setup, "remove_env_value", lambda *a: True)
    monkeypatch.setattr(setup, "save_config", lambda *a: None)
    cfg = {"agent": {"max_turns": 500}, "compression": {"threshold": 0.5}}
    setup.setup_agent_settings(cfg)
    assert cfg["display"]["tool_progress"] == "full"
