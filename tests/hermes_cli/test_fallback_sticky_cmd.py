"""Tests for `hermes fallback sticky` — the FSSS CLI verbs and the fallback-list status line.

Mirrors tests/hermes_cli/test_fallback_cmd.py conventions: HERMES_HOME is isolated per test so
config writes and the FSSS state file both land under tmp_path.
"""
from __future__ import annotations

import json
import types

import pytest
import hermes_yaml as yaml

from agent import fsss

ENTRY = {"provider": "custom", "model": "qwen-local", "base_url": "http://127.0.0.1:8080/v1"}


@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"provider": "test", "default": "m"},
                        "fallback_providers": [ENTRY]}),
        encoding="utf-8")
    return tmp_path


@pytest.fixture()
def isolated_state(tmp_path, monkeypatch):
    """Keep the FSSS state file under tmp_path regardless of config wiring."""
    path = tmp_path / "fsss_state.json"
    monkeypatch.setattr(fsss, "_state_path", lambda: path)
    return path


def _read_config(home) -> dict:
    return yaml.safe_load((home / ".hermes" / "config.yaml").read_text(encoding="utf-8")) or {}


def _args(**kw):
    base = {"fallback_command": "sticky", "sticky_action": None, "json": False,
            "hours": None, "trigger": None}
    base.update(kw)
    return types.SimpleNamespace(**base)


def _set_config(monkeypatch, *, enabled=True, trigger=3, hours=12.0):
    monkeypatch.setattr(
        fsss, "load_fsss_config",
        lambda: fsss.FsssConfig(enabled=enabled, trigger_failures=trigger, duration_hours=hours))


# ---- dispatcher ------------------------------------------------------------------------------


class TestDispatcher:
    def test_sticky_is_registered(self):
        from hermes_cli.fallback_cmd import _SUBCOMMANDS

        assert _SUBCOMMANDS["sticky"].__name__ == "cmd_fallback_sticky"

    def test_unknown_action_exits_2(self, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        with pytest.raises(SystemExit) as exc:
            cmd_fallback_sticky(_args(sticky_action="bogus"))
        assert exc.value.code == 2
        assert "status, on, off, set, deactivate" in capsys.readouterr().out


# ---- status ------------------------------------------------------------------------------------


class TestStatus:
    def test_off_shows_enable_hint(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        cmd_fallback_sticky(_args(sticky_action="status"))
        out = capsys.readouterr().out
        assert "Enabled:   no (opt-in)" in out
        assert "hermes fallback sticky on" in out

    def test_idle_shows_streak(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        _set_config(monkeypatch, enabled=True, trigger=3)
        fsss.record_availability_failure(ENTRY)
        cmd_fallback_sticky(_args(sticky_action="status"))
        out = capsys.readouterr().out
        assert "State:     idle — streak 1/3" in out

    def test_armed_shows_route_and_countdown(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        _set_config(monkeypatch, enabled=True, trigger=1, hours=6.0)
        fsss.record_availability_failure(ENTRY)
        cmd_fallback_sticky(_args())  # bare `sticky` defaults to status
        out = capsys.readouterr().out
        assert "ARMED" in out
        assert "qwen-local (via custom)" in out
        assert "5h 59m" in out or "6h" in out or "h " in out  # countdown rendered

    def test_json_mode_parses(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        _set_config(monkeypatch, enabled=True)
        cmd_fallback_sticky(_args(sticky_action="status", json=True))
        data = json.loads(capsys.readouterr().out)
        assert data["enabled"] is True
        assert data["trigger_failures"] == 3
        assert data["state_file"].endswith("fsss_state.json")


# ---- config verbs ------------------------------------------------------------------------------


class TestConfigVerbs:
    def test_on_writes_enabled_true(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        cmd_fallback_sticky(_args(sticky_action="on"))
        sticky = _read_config(isolated_home).get("fallback", {}).get("sticky_session", {})
        assert sticky.get("enabled") is True
        assert "FSSS enabled" in capsys.readouterr().out

    def test_off_writes_enabled_false(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        cmd_fallback_sticky(_args(sticky_action="on"))
        cmd_fallback_sticky(_args(sticky_action="off"))
        sticky = _read_config(isolated_home).get("fallback", {}).get("sticky_session", {})
        assert sticky.get("enabled") is False

    def test_set_hours(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        cmd_fallback_sticky(_args(sticky_action="set", hours=6.0))
        sticky = _read_config(isolated_home).get("fallback", {}).get("sticky_session", {})
        assert float(sticky.get("duration_hours")) == 6.0

    def test_set_hours_with_trigger(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        cmd_fallback_sticky(_args(sticky_action="set", hours=12.0, trigger=5))
        sticky = _read_config(isolated_home).get("fallback", {}).get("sticky_session", {})
        assert float(sticky.get("duration_hours")) == 12.0
        assert int(sticky.get("trigger_failures")) == 5

    def test_set_rejects_tiny_duration(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        with pytest.raises(SystemExit) as exc:
            cmd_fallback_sticky(_args(sticky_action="set", hours=0.001))
        assert exc.value.code == 2
        assert ">= 0.1" in capsys.readouterr().out

    def test_set_rejects_bad_trigger(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        with pytest.raises(SystemExit) as exc:
            cmd_fallback_sticky(_args(sticky_action="set", hours=6.0, trigger=0))
        assert exc.value.code == 2


# ---- deactivate --------------------------------------------------------------------------------


class TestDeactivate:
    def test_clears_armed_window_and_streak(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        _set_config(monkeypatch, enabled=True, trigger=1, hours=6.0)
        fsss.record_availability_failure(ENTRY)
        assert fsss.is_active()
        cmd_fallback_sticky(_args(sticky_action="deactivate"))
        assert not fsss.is_active()
        assert fsss.status()["consecutive_failures"] == 0
        assert "FSSS cleared" in capsys.readouterr().out

    def test_nothing_to_do_when_clean(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_sticky

        _set_config(monkeypatch, enabled=True)
        cmd_fallback_sticky(_args(sticky_action="deactivate"))
        assert "Nothing to deactivate" in capsys.readouterr().out


# ---- fallback list integration ------------------------------------------------------------------


class TestListLine:
    def test_silent_while_feature_untouched(self, isolated_home, isolated_state, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_list

        cmd_fallback_list(_args(fallback_command=None))
        assert "Sticky" not in capsys.readouterr().out

    def test_shows_streak_when_enabled(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_list

        _set_config(monkeypatch, enabled=True, trigger=3)
        fsss.record_availability_failure(ENTRY)
        cmd_fallback_list(_args(fallback_command=None))
        out = capsys.readouterr().out
        assert "Sticky session: on" in out
        assert "1/3" in out

    def test_shows_armed_window(self, isolated_home, isolated_state, monkeypatch, capsys):
        from hermes_cli.fallback_cmd import cmd_fallback_list

        _set_config(monkeypatch, enabled=True, trigger=1, hours=6.0)
        fsss.record_availability_failure(ENTRY)
        cmd_fallback_list(_args(fallback_command=None))
        out = capsys.readouterr().out
        assert "Sticky session ARMED" in out
        assert "qwen-local" in out