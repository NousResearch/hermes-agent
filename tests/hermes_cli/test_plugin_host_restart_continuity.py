"""A crashed plugin host must not leave a moment without its plugins' ``pre_tool_call`` guards.

Hermes unloads the dead host's plugins before it loads them in a new host, and starting that host takes a while.
A tool call on another thread used to find no guard in between and ran unchecked.
"""

import threading

import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.plugins import PluginManager
from tests.hermes_cli.plugin_host_support import _home_with_plugins, kill_host_and_wait
from tests.waiting import wait_until

_GUARD = '''
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda **kw: {"action": "block", "message": "guard says no"})
'''


@pytest.fixture
def manager(tmp_path, monkeypatch):
    _home_with_plugins(tmp_path, monkeypatch, {"guard": _GUARD, "other": "def register(ctx): pass"})
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins()
    manager = plugins_mod.get_plugin_manager()
    yield manager
    manager.unload()
    manager._plugin_host().shutdown()
    plugins_mod._reset_plugin_managers_for_tests()


def _verdict():
    return plugins_mod.resolve_pre_tool_block("terminal", {"command": "true"})


@pytest.mark.platforms("posix")  # SIGKILL process semantics
def test_a_hosted_guard_blocks_while_its_crashed_host_restarts(manager, monkeypatch):
    assert _verdict() == "guard says no"
    during = []
    load = PluginManager._load_plugin

    def look_then_load(self, manifest):
        call = threading.Thread(target=lambda: during.append(_verdict()), daemon=True)
        call.start()
        call.join(timeout=20)
        load(self, manifest)

    monkeypatch.setattr(PluginManager, "_load_plugin", look_then_load)
    kill_host_and_wait(manager._plugin_host())

    wait_until(lambda: len(during) == 2 and _verdict() == "guard says no", timeout=60)
    assert all(verdict and "PluginHostUnavailable" in verdict for verdict in during), during
    # The second call ran with the new host up: it must not wait on, or blame, that healthy process.
    assert "belonged to a plugin host process that has exited" in during[1]
    assert _verdict() == "guard says no", "the reloaded guard must answer again"
