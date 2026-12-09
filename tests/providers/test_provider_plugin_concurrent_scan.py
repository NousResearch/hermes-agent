"""Threads scanning one profile home at the same time all end up with its provider plugin registered.

Regression: a multiplex gateway resolves several sessions of one profile on different threads. Each thread's
first lookup scanned the home; the first imported the plugin into its staging layer, and every other thread
found the module already in ``sys.modules`` (still executing), skipped the import and published its own EMPTY
staging layer. That removed the provider from the home and recorded the tree as live, so no later scan imported
it again: "Unknown provider '<name>'" for that profile, and no row in the model picker, until a restart.
"""

from __future__ import annotations

import sys
import textwrap
import threading
import types

import pytest

# The import holds until every other thread's lookup has returned (the bug: they return at once, having
# published an empty layer) or, bounded, while they wait on this import (the fix). Never a timing guess.
_INIT = textwrap.dedent("""
    import _demo_slow_gate as gate
    from providers import register_provider
    from providers.base import ProviderProfile

    gate.others_returned.wait(2)
    register_provider(ProviderProfile(name="demo-slow", aliases=("demo-slow-alias",),
                                      base_url="process://demo-slow", auth_type="external_process"))
""")


def _reset_providers():
    import providers

    providers._REGISTRY.clear()
    providers._ALIASES.clear()
    providers._HOME_LAYERS.clear()
    providers._PROVIDER_LIST_CACHE = None
    providers._discovered = False
    for mod in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[mod]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _reset_providers()
    plugin = tmp_path / "plugins" / "demo-slow"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: demo-slow\nkind: model-provider\nversion: 1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_INIT, encoding="utf-8")
    yield tmp_path
    _reset_providers()


def test_concurrent_first_scans_of_one_home_keep_its_provider_plugin(home, monkeypatch):
    import providers
    from providers import get_provider_profile

    # Process-wide discovery first, then forget the home's layer: the threads below race only on the home scan.
    providers.list_providers()
    providers._HOME_LAYERS.clear()
    for mod in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[mod]

    threads = 8
    barrier = threading.Barrier(threads)
    seen: list[object] = []
    gate = types.ModuleType("_demo_slow_gate")
    gate.others_returned = threading.Event()
    monkeypatch.setitem(sys.modules, "_demo_slow_gate", gate)
    seen_lock = threading.Lock()

    def lookup():
        barrier.wait()
        profile = get_provider_profile("demo-slow")
        with seen_lock:
            seen.append(profile)
            if len(seen) == threads - 1:  # every thread but the importer is back
                gate.others_returned.set()

    workers = [threading.Thread(target=lookup) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    profile = get_provider_profile("demo-slow")
    assert profile is not None  # the plugin survived the race ...
    assert get_provider_profile("demo-slow-alias") is profile
    assert seen == [profile] * threads  # ... and no thread was told the provider does not exist


_CYCLE_INIT = textwrap.dedent("""
    import {gate} as gate
    from providers import register_provider
    from providers.base import ProviderProfile

    gate.plugin_running.set()
    gate.module_importing.wait(5)
    import {module}  # blocks on the module lock the other thread holds while importing it
    register_provider(ProviderProfile(name="demo-cycle", base_url="process://demo-cycle",
                                      auth_type="external_process"))
""")

_CYCLE_MODULE = textwrap.dedent("""
    import {gate} as gate
    from providers import get_provider_profile

    gate.module_importing.set()
    gate.plugin_running.wait(5)
    gate.module_saw = get_provider_profile("demo-cycle")  # a scan of the home whose plugin is mid-import
""")


def test_a_plugin_import_waiting_on_a_scanning_threads_module_import_does_not_deadlock(
        tmp_path, monkeypatch):
    """Thread A is mid-import of a module whose import scans the home; thread B is importing the home's
    plugin, which imports that same module. B waits on A's module lock, so A must not wait on B for good."""
    import types

    import providers
    from providers import get_provider_profile, plugin_reload

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugin_reload, "_IMPORT_WAIT_SECONDS", 0.5)
    _reset_providers()
    tag = tmp_path.name.replace("-", "_")
    gate_name, module_name = f"_demo_cycle_gate_{tag}", f"_demo_cycle_module_{tag}"
    gate = types.ModuleType(gate_name)
    gate.plugin_running, gate.module_importing, gate.module_saw = threading.Event(), threading.Event(), None
    monkeypatch.setitem(sys.modules, gate_name, gate)
    (tmp_path / f"{module_name}.py").write_text(_CYCLE_MODULE.format(gate=gate_name), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    home.mkdir()
    providers.list_providers()  # process-wide discovery first, then a fresh layer the threads below scan
    providers._HOME_LAYERS.clear()
    plugin = home / "plugins" / "demo-cycle"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: demo-cycle\nkind: model-provider\nversion: 1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_CYCLE_INIT.format(gate=gate_name, module=module_name), encoding="utf-8")

    scanning = threading.Thread(target=get_provider_profile, args=("demo-cycle",), daemon=True)
    importing = threading.Thread(target=__import__, args=(module_name,), daemon=True)
    try:
        scanning.start()
        assert gate.plugin_running.wait(5)
        importing.start()
        scanning.join(10)
        importing.join(10)
        assert not scanning.is_alive() and not importing.is_alive(), "deadlocked"
        assert get_provider_profile("demo-cycle") is not None
    finally:
        sys.modules.pop(module_name, None)
        _reset_providers()


_OVERLAP_INIT = textwrap.dedent("""
    import _demo_overlap_gate as gate
    from providers import register_provider
    from providers.base import ProviderProfile

    {step}
    register_provider(ProviderProfile(name="{name}", base_url="process://{name}", auth_type="external_process"))
""")


def _write_provider_plugin(home, name, init):
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\nversion: 1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(init, encoding="utf-8")


def test_a_provider_installed_after_overlapping_scans_reaches_the_auth_registry(tmp_path, monkeypatch):
    """Scans on two threads overlap (A starts, B starts, A ends, B ends); a provider installed afterwards and
    picked up by a forced refresh is mirrored into ``hermes_cli.auth``. Regression: each scan saved and
    restored one shared "discovering" flag, so B restored the True it saw while A ran, and every later
    scan skipped the auth mirror as if still mid-discovery."""
    import providers
    from hermes_cli import auth as auth_mod
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    _reset_providers()
    providers.list_providers()  # process-wide discovery first: only the home scans below overlap
    providers._HOME_LAYERS.clear()
    gate = types.ModuleType("_demo_overlap_gate")
    gate.b_scanning, gate.a_done = threading.Event(), threading.Event()
    monkeypatch.setitem(sys.modules, "_demo_overlap_gate", gate)
    _write_provider_plugin(home_a, "demo-overlap-a", _OVERLAP_INIT.format(name="demo-overlap-a",
                                                                          step="gate.b_scanning.wait(5)"))
    _write_provider_plugin(home_b, "demo-overlap-b", _OVERLAP_INIT.format(
        name="demo-overlap-b", step="gate.b_scanning.set(); gate.a_done.wait(5)"))

    def scan(home):
        token = set_hermes_home_override(home)
        try:
            providers.get_provider_profile(f"demo-overlap-{home.name}")
        finally:
            reset_hermes_home_override(token)

    first, second = threading.Thread(target=scan, args=(home_a,)), threading.Thread(target=scan, args=(home_b,))
    try:
        first.start()
        second.start()
        first.join(10)
        gate.a_done.set()
        second.join(10)
        _write_provider_plugin(home_a, "demo-overlap-new", _OVERLAP_INIT.format(name="demo-overlap-new", step=""))
        providers.refresh_bound_home()
        assert "demo-overlap-new" in auth_mod.PROVIDER_REGISTRY
    finally:
        for key in [k for k in dict.keys(auth_mod.PROVIDER_REGISTRY) if k.startswith("demo-overlap")]:
            dict.pop(auth_mod.PROVIDER_REGISTRY, key)
        _reset_providers()
