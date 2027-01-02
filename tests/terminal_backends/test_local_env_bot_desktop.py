"""Terminal child envs route GUI launches to the running Bot Desktop (#125830)."""

import pytest

from terminal_backends.local import _make_run_env


def _publish(monkeypatch, value):
    monkeypatch.setattr("bots.desktop.runtime.published_env", lambda: value)


def test_running_bot_desktop_display_rides_along(monkeypatch):
    _publish(
        monkeypatch,
        {
            "DISPLAY": ":20",
            "XAUTHORITY": "/run/hermes/bot-desktop/xauth",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/hermes/bot-desktop/bus",
        },
    )
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    env = _make_run_env({})
    assert env["DISPLAY"] == ":20"
    assert env["XAUTHORITY"] == "/run/hermes/bot-desktop/xauth"
    assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/run/hermes/bot-desktop/bus"
    # X11 desktop: a leaked Wayland socket flips GTK/Chromium backends
    assert "WAYLAND_DISPLAY" not in env


def test_running_bot_desktop_beats_the_session_snapshot(monkeypatch):
    _publish(monkeypatch, {"DISPLAY": ":20"})
    monkeypatch.setenv("DISPLAY", ":0")
    env = _make_run_env({"DISPLAY": ":0"})  # login snapshot captured the seat display
    assert env["DISPLAY"] == ":20"


def test_stopped_bot_desktop_leaves_the_seat_env_alone(monkeypatch):
    _publish(monkeypatch, {})
    monkeypatch.setenv("DISPLAY", ":0")
    env = _make_run_env({})
    assert env["DISPLAY"] == ":0"
    assert "XAUTHORITY" not in env or env.get("XAUTHORITY") == ""


@pytest.mark.parametrize("configured", [False, True])
def test_bot_desktop_start_keeps_terminal_xdg_paths(monkeypatch, configured):
    user_xdg = {
        "XDG_CONFIG_HOME": "/user/config",
        "XDG_CACHE_HOME": "/user/cache",
        "XDG_DATA_HOME": "/user/data",
    }
    for key, value in user_xdg.items():
        if configured:
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)

    _publish(monkeypatch, {})
    before = _make_run_env({})
    _publish(
        monkeypatch,
        {
            "DISPLAY": ":20",
            "XDG_CONFIG_HOME": "/bot-desktop/xdg",
            "XDG_CACHE_HOME": "/bot-desktop/xdg/.cache",
            "XDG_DATA_HOME": "/bot-desktop/xdg/.local-share",
        },
    )
    after = _make_run_env({})

    expected = user_xdg if configured else {}
    assert {key: before[key] for key in user_xdg if key in before} == expected
    assert {key: after[key] for key in user_xdg if key in after} == expected
    assert after["DISPLAY"] == ":20"


def test_routing_does_not_stamp_bot_desktop_activity(monkeypatch):
    stamps = []
    _publish(monkeypatch, {"DISPLAY": ":20"})
    monkeypatch.setattr(
        "bots.desktop.runtime.touch_activity", lambda: stamps.append(1)
    )
    _make_run_env({})
    # A plain terminal command is not screen use; idle_stop_minutes must stay effective.
    assert stamps == []
