"""Messaging-gateway plugin slash commands must resolve and run under the chat's profile.

Twin of ``tests/tui_gateway/test_plugin_command_profile_scope.py`` for the messaging
dispatch (``gateway/run_inbound_hooks.py::_hm_dispatch_plugin_command``): a bare registry
lookup answers for the LAUNCH profile only. The dispatch used to resolve the handler
against the launch profile's registry (and fall back to the active home's manager on a
dict-key miss), so on a multiplexed host a secondary chat ran the launch profile's plugin
with no credential scope — ``get_secret`` failing closed with ``UnscopedSecretError`` —
and a plugin enabled only in the session profile was reported "unknown".

Lookup AND handler invocation must both run inside the session profile's runtime scope.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

# Module level (not test-body): importing gateway.run boots hermes_bootstrap's
# install probe, which reads the platform-default home — under the home-I/O guard
# (armed per test) that fails the run with a "TEST BUG" assertion.
from gateway.run import _async_profile_runtime_scope


def _plugin_pkg(home, slug: str, command: str) -> None:
    pkg = home / "plugins" / slug
    pkg.mkdir(parents=True)
    (pkg / "plugin.yaml").write_text(
        f"name: {slug}\nversion: 1.0.0\ndescription: probe\nauthor: probe\n",
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text(
        "def register(ctx):\n"
        "    def _handler(args):\n"
        "        return 'ran'\n"
        f"    ctx.register_command({command!r}, handler=_handler, description='probe')\n",
        encoding="utf-8",
    )


@pytest.fixture
def plugin_homes(tmp_path, monkeypatch):
    """Launch home with a launch-only plugin; secondary profile with its own plugin + secret."""
    launch = tmp_path / ".hermes"
    launch.mkdir()
    (launch / "config.yaml").write_text(
        "plugins:\n  enabled:\n    - probe-launch\n", encoding="utf-8"
    )
    (launch / ".env").write_text("PROBE_KEY=launch-key\n", encoding="utf-8")
    _plugin_pkg(launch, "probe-launch", "launchonly")

    secondary = launch / "profiles" / "infra"
    secondary.mkdir(parents=True)
    (secondary / "config.yaml").write_text(
        "plugins:\n  enabled:\n    - probe-infra\n", encoding="utf-8"
    )
    (secondary / ".env").write_text("PROBE_KEY=infra-key\n", encoding="utf-8")
    _plugin_pkg(secondary, "probe-infra", "infra-only")

    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("PROBE_KEY", "launch-key")

    from hermes_cli import plugins as plugins_mod

    plugins_mod._reset_plugin_managers_for_tests()
    yield {"launch": launch, "secondary": secondary}
    plugins_mod._reset_plugin_managers_for_tests()


class _Source:
    """Minimal SessionSource stand-in: the dispatch only forwards it."""

    def __init__(self, profile_home: Path):
        self.profile_home = profile_home


def _make_dispatch(plugin_homes, monkeypatch):
    """A dispatcher wired to the real profile-scope machinery and a recording handler."""
    from gateway.run_inbound_hooks import GatewayInboundHooksMixin

    observed: list[tuple[str, str]] = []

    async def _recorder(plugin_handler, event, source, **kwargs):
        from agent.secret_scope import get_secret
        from hermes_constants import get_hermes_home

        observed.append((get_hermes_home().name, get_secret("PROBE_KEY")))
        return "ran"

    dispatch = GatewayInboundHooksMixin()

    def _scope_for(source):
        return _async_profile_runtime_scope(Path(source.profile_home))

    # The scope helper lives on the turn mixin (MRO-bound in production); set it on the
    # bare instance (raising=False: the bare mixin has no such attribute).
    monkeypatch.setattr(dispatch, "_async_profile_scope_for_source", _scope_for, raising=False)
    # The per-platform slash-access gate lives on the busy mixin (MRO-bound in production).
    # A bare dispatcher consults no allowlist, so every command passes: None = not denied.
    monkeypatch.setattr(dispatch, "_check_slash_access", lambda source, cmd: None, raising=False)
    monkeypatch.setattr(dispatch, "_hm_run_plugin_handler", _recorder)
    return dispatch._hm_dispatch_plugin_command, observed


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


@pytest.mark.parametrize("typed", ["infra-only", "infra_only"])
def test_secondary_profile_command_runs_in_its_own_scope(plugin_homes, monkeypatch, typed):
    """A plugin enabled only in the session profile fires there — and its handler observes
    the secondary home and the secondary secret (scope bound for lookup AND invocation).
    The underscore form is Telegram's autocomplete spelling of a hyphenated command."""
    dispatch, observed = _make_dispatch(plugin_homes, monkeypatch)
    secondary = _Source(plugin_homes["secondary"])

    handled, result, command = _run(dispatch(None, secondary, typed))

    assert (handled, result, command) == (True, "ran", typed)
    assert observed == [("infra", "infra-key")]


def test_launch_only_plugin_not_fired_in_secondary_chat(plugin_homes, monkeypatch):
    """A plugin registered only in the launch profile is NOT known in the secondary chat:
    the dispatch returns unhandled instead of running foreign code with no secret scope."""
    dispatch, observed = _make_dispatch(plugin_homes, monkeypatch)
    secondary = _Source(plugin_homes["secondary"])

    assert _run(dispatch(None, secondary, "launchonly")) == (False, None, "launchonly")
    assert observed == []


def test_launch_profile_command_runs_in_launch_scope(plugin_homes, monkeypatch):
    """Regression guard for the other direction: the launch profile's own chat still
    dispatches its plugin, and the handler runs under the launch home's credentials."""
    dispatch, observed = _make_dispatch(plugin_homes, monkeypatch)
    launch = _Source(plugin_homes["launch"])

    handled, result, command = _run(dispatch(None, launch, "launchonly"))

    assert (handled, result, command) == (True, "ran", "launchonly")
    assert observed == [(".hermes", "launch-key")]