"""``/autolearn``: show or persist ``auxiliary.background_review.level`` from any surface."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import hermes_yaml as yaml
from hermes_cli.autolearn import run_autolearn_command


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


def _saved(home):
    path = home / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


@pytest.mark.parametrize("arg", [None, "", "  "])
def test_bare_command_reports_the_level_without_writing(home, arg):
    result = run_autolearn_command(arg)
    assert (result.ok, result.level, result.changed) == (True, "high", False)
    assert "high" in result.message and "/autolearn" in result.message
    assert not (home / "config.yaml").exists()


@pytest.mark.parametrize("arg, level", [("low", "low"), (" MEDIUM ", "medium"), ("high", "high")])
def test_level_is_saved_and_nothing_else_changes(home, arg, level):
    (home / "config.yaml").write_text(
        "auxiliary:\n  background_review:\n    model: small\n    level: low\n", encoding="utf-8")
    result = run_autolearn_command(arg)
    assert (result.ok, result.level, result.changed) == (True, level, level != "low")
    assert _saved(home)["auxiliary"] == {"background_review": {"model": "small", "level": level}}
    assert run_autolearn_command(None).level == level


@pytest.mark.parametrize("arg", ["off", "lots", "low please"])
def test_unknown_level_shows_usage_and_writes_nothing(home, arg):
    result = run_autolearn_command(arg)
    assert not result.ok and "low|medium|high" in result.message
    assert not (home / "config.yaml").exists()


@pytest.mark.parametrize("arg", [None, "low"])
def test_says_when_automatic_reviews_are_disabled(home, arg):
    (home / "config.yaml").write_text(
        "auxiliary:\n  background_review:\n    enabled: false\n", encoding="utf-8")
    result = run_autolearn_command(arg)
    assert result.ok and "auxiliary.background_review.enabled" in result.message
    assert _saved(home)["auxiliary"]["background_review"]["enabled"] is False


def test_managed_level_is_refused(home, tmp_path, monkeypatch):
    from hermes_cli import managed_scope

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(
        "auxiliary:\n  background_review:\n    level: medium\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    try:
        result = run_autolearn_command("low")
    finally:
        managed_scope.invalidate_managed_cache()
    assert (result.ok, result.level, result.changed) == (False, "medium", False)
    assert "managed" in result.message.lower()
    assert not (home / "config.yaml").exists()


def test_saved_level_reaches_the_next_review(home):
    from agent import background_review as bg

    agent = SimpleNamespace(_SKILL_REVIEW_PROMPT=bg._SKILL_REVIEW_PROMPT)
    run_autolearn_command("low")
    _target, low = bg.spawn_background_review_thread(agent, [], review_skills=True)
    run_autolearn_command("high")
    _target, high = bg.spawn_background_review_thread(agent, [], review_skills=True)
    assert low != high == bg._SKILL_REVIEW_PROMPT


def test_classic_cli_prints_the_reply(home):
    from hermes_cli import cli_commands_mixin

    with patch.object(cli_commands_mixin, "_cp") as printed:
        cli_commands_mixin.CLICommandsMixin._handle_autolearn_command(SimpleNamespace(), "/autolearn low")
    assert "low" in printed.call_args.args[0]
    assert _saved(home)["auxiliary"]["background_review"]["level"] == "low"


def test_package_managed_install_says_why_it_refused(home):
    from hermes_cli.config import ensure_hermes_home

    ensure_hermes_home()  # a managed install is laid out by its package, never by Hermes
    with patch("hermes_cli.config.is_managed", return_value=True):
        result = run_autolearn_command("low")
    assert (result.ok, result.changed) == (False, False)
    assert "managed" in result.message.lower()
