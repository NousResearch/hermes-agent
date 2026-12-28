import subprocess
from unittest.mock import patch

import pytest

from tools.computer_use import cua_backend
from tools.computer_use.cua_backend_device import _DeviceCuaSession

pytestmark = pytest.mark.platforms("linux")

_VAR = "CUA_DRIVER_RS_ENABLE_WAYLAND"


def _child_env(base_env, native_wayland):
    config = {"computer_use": {"native_wayland": native_wayland}}
    with patch("hermes_cli.config.load_config", return_value=config):
        return cua_backend.cua_driver_child_env(base_env)


def test_configured_native_wayland_reaches_linux_wayland_child():
    assert _child_env({"WAYLAND_DISPLAY": "wayland-1"}, True)[_VAR] == "1"


def test_native_wayland_not_injected_without_wayland_display():
    assert _VAR not in _child_env({"DISPLAY": ":0"}, True)
    assert _VAR not in _child_env({"DISPLAY": ":0"}, False)


@pytest.mark.parametrize("exported, sent", [(None, "0"), (" ", "0"), ("0", "0"), ("1", "1"), ("yes", "yes")])
def test_native_wayland_is_off_unless_the_user_exported_it(exported, sent):
    """The driver decides by desktop when the variable is unset or blank, so Hermes never leaves it that way."""
    env = {"WAYLAND_DISPLAY": "wayland-1", "XDG_CURRENT_DESKTOP": "GNOME"}
    assert _child_env({**env, **({} if exported is None else {_VAR: exported})}, False)[_VAR] == sent


@pytest.mark.parametrize("exported, sent", [(None, "0"), (" ", "0"), ("1", "1")])
def test_connected_computer_daemon_is_off_unless_that_computer_exported_it(tmp_path, exported, sent):
    """The real daemon script, run by a real shell, with a stand-in driver that writes down what it was given."""
    seen, driver = tmp_path / "seen", tmp_path / "cua-driver"
    driver.write_text(f'#!/bin/sh\n[ "$1" = serve ] && printf %s "${{{_VAR}-unset}}" > "{seen}"\nexit 0\n', encoding="utf-8")
    driver.chmod(0o755)
    session = _DeviceCuaSession(lambda: None, str(tmp_path), "standard")
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", **({} if exported is None else {_VAR: exported})}
    script = session._watched_serve().replace("sleep 30", "sleep 0.1")
    subprocess.run(["sh", "-c", script], env=env, timeout=30, check=True)
    assert seen.read_text(encoding="utf-8-sig") == sent
