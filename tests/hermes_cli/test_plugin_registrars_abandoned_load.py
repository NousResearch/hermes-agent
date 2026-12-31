"""After a plugin's load times out, nothing its abandoned worker calls on ``ctx`` may land: every
registrar is a no-op, including the ones a ``PluginContext`` mixin contributes
(``register_idle_task`` on ``PluginIdleTaskCtxMixin``)."""

from __future__ import annotations

import pytest

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _is_registrar(name: str) -> bool:
    return name.startswith("register_") or name in {"subscribe", "on_unload"}


def _abandoned():
    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="late", key="late", source="user"), manager)
    ctx._abandon_load()
    return manager, ctx


def test_every_registrar_is_ignored_after_an_abandoned_load(home):
    manager, ctx = _abandoned()
    registrars = sorted(name for name in dir(PluginContext)
                        if _is_registrar(name) and callable(getattr(PluginContext, name)))
    # Mixin-defined registrars are part of the surface the guard has to cover.
    assert {"register_tool", "register_hook", "subscribe", "on_unload", "register_idle_task"} <= set(registrars)

    unguarded = []
    for name in registrars:
        try:
            if getattr(ctx, name)() is not None:  # the guard returns before the registrar runs
                unguarded.append(name)
        except TypeError:  # the registrar itself ran and asked for its arguments
            unguarded.append(name)

    assert unguarded == []
    assert manager._ownership_ledger == {}
