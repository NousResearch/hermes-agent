"""A Remote Config update changes no local file, but it can remove a shell hook: the block of an unapproved
``fail_closed`` guard must go with it, for a home the gateway serves and for one armed on delivery."""
from __future__ import annotations

import pytest

from agent import shell_hooks
from hermes_cli import plugins
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.config_backends import remote as remote_pkg

from .stub_plane import StubPlane, remote_env

GUARD = {"hooks": {"pre_tool_call": [{"matcher": "terminal", "command": "/nonexistent/guard", "fail_closed": True}]}}
NO_GUARD = {"model": {"default": "kept"}}


@pytest.fixture
def plane(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_ACCEPT_HOOKS", "HERMES_SAFE_MODE", "HERMES_IGNORE_USER_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    with StubPlane() as p:
        for key, value in remote_env(p).items():
            monkeypatch.setenv(key, value)
        remote_pkg._reset_for_tests()
        shell_hooks.reset_for_tests()
        p.home = home
        yield p
        shell_hooks.reset_for_tests()
        remote_pkg._reset_for_tests()


def _blocked():
    results = plugins.invoke_hook("pre_tool_call", tool_name="terminal", args={"command": "ls"}, session_id="s")
    return any(isinstance(r, dict) and r.get("action") == "block" for r in results)


def test_a_home_armed_on_delivery_follows_a_remote_update(plane):
    home = plane.home / "profiles" / "worker"
    home.mkdir(parents=True)
    plane.profile("worker")["values"] = GUARD
    token = set_hermes_home_override(str(home))
    try:
        assert _blocked()
        plane.profile("worker").update(values=NO_GUARD, version=1)
        remote_pkg.get_remote_backend().poll_all()
        assert not _blocked()
    finally:
        reset_hermes_home_override(token)


def test_the_gateways_watcher_follows_a_remote_update(plane):
    plane.upper = GUARD  # before the import, which reads the config
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=False)
    seen = runner._resync_changed_hook_consent({plane.home}, {})
    assert _blocked()
    plane.upper = NO_GUARD
    remote_pkg.get_remote_backend().poll_all()
    runner._resync_changed_hook_consent({plane.home}, seen)
    assert not _blocked()
