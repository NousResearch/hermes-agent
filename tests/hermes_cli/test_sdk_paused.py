"""Plugins read the emergency stop through the SDK, in both plugin isolation modes."""

import json
import os

import pytest

from agent import estop
from hermes_cli import plugins
from hermes_cli.plugin_sdk.policy import HostPolicy
from hermes_sdk.testing import FakePolicy
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_PLUGIN = """
import os
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()

@plugin.tool
def pause_state(ctx: ToolCall):
    return [os.getpid(), ctx.services.policy.paused()]
"""


@pytest.fixture(params=["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def loaded(request, tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"pause-state": _PLUGIN}, isolation=request.param)
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        pid = os.getpid() if request.param == "in_process" else manager._plugin_host().info["pid"]
        assert (pid == os.getpid()) is (request.param == "in_process")
        yield home, pid
    finally:
        manager.unload()


def _read():
    return json.loads(handle_function_call("pause_state", {}))


def test_paused_follows_pause_and_resume(loaded, monkeypatch):
    _, pid = loaded
    assert _read() == [pid, False]
    estop.pause_command("testing")
    assert _read() == [pid, True]
    estop.pause_command("off")
    assert _read() == [pid, False]

    def unreadable():
        raise PermissionError("cannot read the pause state")

    monkeypatch.setattr(estop, "is_engaged", unreadable)
    assert _read() == [pid, True]


def test_paused_reads_the_owning_profile_and_the_global_stop(tmp_path, monkeypatch):
    profile = tmp_path / "profiles" / "worker"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    worker, root = HostPolicy(lambda: profile), HostPolicy(lambda: tmp_path)
    assert (worker.paused(), root.paused()) == (False, False)
    (profile / "ESTOP").touch()
    assert (worker.paused(), root.paused()) == (True, False)
    (profile / "ESTOP").unlink()
    (tmp_path / "ESTOP").touch()
    assert (worker.paused(), root.paused()) == (True, True)


def test_offline_fake_is_not_paused_by_default():
    assert FakePolicy().paused() is False
    assert FakePolicy(paused=True).paused() is True
