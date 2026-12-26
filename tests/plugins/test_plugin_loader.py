"""Regression tests for directory-plugin module loading."""

from __future__ import annotations

import importlib
import logging
import shutil
import sys
import threading
from types import SimpleNamespace

import pytest

from plugins.plugin_loader import load_plugin_module


def test_failed_sibling_is_removed_before_init_handles_missing_import(tmp_path):
    """A failed eager sibling import must remain catchable as ModuleNotFoundError."""
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "broken.py").write_text(
        "from .missing_dependency import value\n",
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text(
        "try:\n"
        "    from .broken import value\n"
        "except ModuleNotFoundError:\n"
        "    fallback_used = True\n",
        encoding="utf-8",
    )
    module_name = "test_plugin_loader_package.failed_sibling"

    try:
        module = load_plugin_module(
            module_name,
            plugin_dir,
            parents=(),
            logger=logging.getLogger(__name__),
        )

        assert module is not None
        assert module.fallback_used is True
        assert f"{module_name}.broken" not in sys.modules
    finally:
        for name in tuple(sys.modules):
            if name == module_name or name.startswith(f"{module_name}."):
                sys.modules.pop(name, None)


def test_successful_sibling_remains_available_on_loaded_module(tmp_path):
    """Cleaning failed siblings must not alter the eager success path."""
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "helper.py").write_text("value = 42\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "from .helper import value\n",
        encoding="utf-8",
    )
    module_name = "test_plugin_loader_package.successful_sibling"

    try:
        module = load_plugin_module(
            module_name,
            plugin_dir,
            parents=(),
            logger=logging.getLogger(__name__),
        )

        assert module is not None
        assert module.value == 42
        assert module.helper.value == 42
    finally:
        for name in tuple(sys.modules):
            if name == module_name or name.startswith(f"{module_name}."):
                sys.modules.pop(name, None)


def test_concurrent_load_waits_for_the_first_load(tmp_path, monkeypatch):
    """A second caller never receives the half-built shell published mid-load. An agent build waits
    out a slow first import; a per-turn caller in bounded_load_wait() refuses after the bound instead."""
    import plugins.plugin_loader as loader

    monkeypatch.setattr(loader, "_CONCURRENT_LOAD_WAIT_SECS", 0.3)
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    gate_name = "_test_plugin_loader_race_gate"
    gate = SimpleNamespace(entered=threading.Event(), release=threading.Event())
    sys.modules[gate_name] = gate
    (plugin_dir / "slow.py").write_text(
        f"import sys\ngate = sys.modules[{gate_name!r}]\n"
        "gate.entered.set()\ngate.release.wait(10)\n",
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    module_name = "test_plugin_loader_package.concurrent_load"
    results = {}

    def load(key):
        results[key] = load_plugin_module(module_name, plugin_dir, parents=(),
                                          logger=logging.getLogger(__name__))

    def bounded(key):
        with loader.bounded_load_wait():
            load(key)

    first = threading.Thread(target=load, args=("first",))
    build = threading.Thread(target=load, args=("build",))
    turn = threading.Thread(target=bounded, args=("turn",))
    try:
        first.start()
        assert gate.entered.wait(5)
        build.start()
        build.join(1)  # well past the bound
        assert build.is_alive(), f"agent build gave up on a slow import: {results.get('build')!r}"
        turn.start()
        turn.join(5)
        assert not turn.is_alive(), "per-turn caller blocked on the hung first load"
        assert results["turn"] is None
        bounded("stalled")  # later bounded callers refuse at once while the import is still hung
        assert results["stalled"] is None
        gate.release.set()
        first.join(10)
        build.join(10)
        assert hasattr(results["first"], "register")
        assert results["build"] is results["first"]
        bounded("after")
        assert results["after"] is results["first"]

        # A cross-thread cycle through importlib's own module lock (thread A imports a helper that
        # loads the plugin; thread B loads the plugin, which imports the helper) must not deadlock.
        monkeypatch.setattr(loader, "_CONCURRENT_LOAD_WAIT_SECS", 60)
        cyc_dir, helper = tmp_path / "cyc", "_test_plugin_loader_cycle_helper"
        cyc_dir.mkdir()
        cyc_name = "test_plugin_loader_package.cycle"
        gate.helper, gate.loader = threading.Event(), threading.Event()
        monkeypatch.syspath_prepend(str(tmp_path))
        (tmp_path / f"{helper}.py").write_text(
            f"import sys, logging, pathlib\nfrom plugins.plugin_loader import load_plugin_module\n"
            f"gate = sys.modules[{gate_name!r}]\ngate.helper.set()\ngate.loader.wait(10)\n"
            f"mod = load_plugin_module({cyc_name!r}, pathlib.Path({str(cyc_dir)!r}), parents=(),"
            " logger=logging.getLogger('x'))\n", encoding="utf-8")
        (cyc_dir / "__init__.py").write_text(
            f"import sys\nsys.modules[{gate_name!r}].loader.set()\nimport {helper}\n"
            "def register(ctx):\n    pass\n", encoding="utf-8")
        a = threading.Thread(target=importlib.import_module, args=(helper,), daemon=True)
        b = threading.Thread(target=load_plugin_module, args=(cyc_name, cyc_dir),
                             kwargs={"parents": (), "logger": logging.getLogger(__name__)}, daemon=True)
        a.start()
        assert gate.helper.wait(5)
        b.start()
        a.join(5)
        b.join(5)
        assert not a.is_alive() and not b.is_alive(), "loader lock and import lock deadlocked"
        assert hasattr(sys.modules[cyc_name], "register")
    finally:
        gate.release.set()
        getattr(gate, "loader", threading.Event()).set()
        sys.modules.pop(gate_name, None)
        sys.modules.pop("_test_plugin_loader_cycle_helper", None)
        for name in tuple(sys.modules):
            if name.startswith("test_plugin_loader_package."):
                sys.modules.pop(name, None)


def test_parent_shells_run_from_their_own_package_folders(tmp_path, monkeypatch):
    """A parent package nested below another one (``hermes_agent.plugins.memory`` once ``plugins`` moves)
    runs its own ``__init__.py``, found through the import system, not a folder under ``plugins/``."""
    memory = tmp_path / "test_loader_root" / "plugins" / "memory"
    (memory / "demo").mkdir(parents=True)
    for package in (memory.parents[1], memory.parent, memory):
        (package / "__init__.py").write_text("SHELL = __file__\n", encoding="utf-8")
    (memory / "demo" / "__init__.py").write_text("LOADED = True\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    parents = ("test_loader_root", "test_loader_root.plugins", "test_loader_root.plugins.memory")

    try:
        module = load_plugin_module(f"{parents[-1]}.demo", memory / "demo", parents=parents,
                                    logger=logging.getLogger(__name__))

        assert module is not None and module.LOADED is True
        assert [getattr(sys.modules.get(name), "SHELL", None) for name in parents] == [
            str(memory.parents[1] / "__init__.py"), str(memory.parent / "__init__.py"), str(memory / "__init__.py")]
    finally:
        for name in tuple(sys.modules):
            if name.partition(".")[0] == "test_loader_root":
                sys.modules.pop(name, None)


@pytest.mark.require_symlinks
def test_stale_cached_module_from_deleted_symlink_reloads(tmp_path):
    """Profile A symlinks the shared plugin and loads it; A is deleted; the shared path (same
    resolved digest, so same module name) must reload instead of returning None forever."""
    shared = tmp_path / "shared" / "demo"
    shared.mkdir(parents=True)
    (shared / "helper.py").write_text("TAG = 'helper'\n", encoding="utf-8")
    (shared / "__init__.py").write_text(
        "from .helper import TAG\nLOADED = True\n", encoding="utf-8")
    profile_a = tmp_path / "profile_a" / "plugins"
    profile_a.mkdir(parents=True)
    (profile_a / "demo").symlink_to(shared, target_is_directory=True)
    module_name = "test_plugin_loader_package.stale_symlink"
    log = logging.getLogger(__name__)
    try:
        first = load_plugin_module(module_name, profile_a / "demo", parents=(), logger=log)
        assert first is not None and first.TAG == "helper"
        # Control: while A exists the shared path reuses the cached module.
        assert load_plugin_module(module_name, shared, parents=(), logger=log) is first

        shutil.rmtree(tmp_path / "profile_a")
        reloaded = load_plugin_module(module_name, shared, parents=(), logger=log)
        assert reloaded is not None and reloaded is not first
        assert reloaded.TAG == "helper"
        assert reloaded.helper is not first.helper  # stale sibling evicted, not rebound
        assert load_plugin_module(module_name, shared, parents=(), logger=log) is reloaded
    finally:
        for name in tuple(sys.modules):
            if name == module_name or name.startswith(f"{module_name}."):
                sys.modules.pop(name, None)


def test_cached_module_from_existing_other_dir_is_still_refused(tmp_path):
    """Stale eviction must not weaken the guard: a cached module whose file still exists in a
    different directory is another plugin's code and is never evicted or reused."""
    dirs = []
    for label in ("one", "two"):
        d = tmp_path / label / "dup"
        d.mkdir(parents=True)
        (d / "__init__.py").write_text(f"TAG = {label!r}\n", encoding="utf-8")
        dirs.append(d)
    module_name = "test_plugin_loader_package.existing_other_dir"
    log = logging.getLogger(__name__)
    try:
        first = load_plugin_module(module_name, dirs[0], parents=(), logger=log)
        assert first is not None and first.TAG == "one"
        assert load_plugin_module(module_name, dirs[1], parents=(), logger=log) is None
        assert sys.modules[module_name] is first
    finally:
        sys.modules.pop(module_name, None)


def test_cached_module_with_unusable_file_is_refused_not_evicted(tmp_path):
    """A cached __file__ of an unusable type must refuse like
    _same_file does, not raise out of the loader or trigger a stale eviction."""
    import types

    plugin_dir = tmp_path / "demo"
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text("LOADED = True\n", encoding="utf-8")
    module_name = "test_plugin_loader_package.unusable_file"
    log = logging.getLogger(__name__)
    try:
        for bad_file in (12345, object()):
            fake = types.ModuleType(module_name)
            fake.__file__ = bad_file
            sys.modules[module_name] = fake
            assert load_plugin_module(module_name, plugin_dir, parents=(), logger=log) is None
            assert sys.modules[module_name] is fake
    finally:
        sys.modules.pop(module_name, None)


def test_failed_package_exec_drops_siblings_for_a_clean_retry(tmp_path, monkeypatch):
    """If __init__ raises after siblings loaded, the retry must reload and bind them instead
    of skipping the orphans the failed attempt left in sys.modules."""
    plugin_dir = tmp_path / "demo"
    plugin_dir.mkdir()
    (plugin_dir / "helper.py").write_text("TAG = 'helper'\n", encoding="utf-8")
    subpkg = plugin_dir / "subpkg"
    subpkg.mkdir()
    (subpkg / "__init__.py").write_text("TAG = 'subpkg'\n", encoding="utf-8")
    flag = tmp_path / "fail.flag"
    flag.write_text("1", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "from pathlib import Path\n"
        "from . import subpkg\n"
        f"if Path({str(flag)!r}).exists():\n"
        "    raise RuntimeError('boom')\n"
        "from .helper import TAG\n",
        encoding="utf-8")
    module_name = "test_plugin_loader_package.failed_exec_retry"
    # Parent package must exist for the nested relative import below.
    import types
    parent = types.ModuleType("test_plugin_loader_package")
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, "test_plugin_loader_package", parent)
    log = logging.getLogger(__name__)
    try:
        try:
            load_plugin_module(module_name, plugin_dir, parents=(), logger=log)
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert module_name not in sys.modules
        assert f"{module_name}.helper" not in sys.modules
        assert f"{module_name}.subpkg" not in sys.modules

        flag.unlink()
        module = load_plugin_module(module_name, plugin_dir, parents=(), logger=log)
        assert module is not None and module.TAG == "helper"
        assert module.helper.TAG == "helper"
        assert module.subpkg.TAG == "subpkg"
    finally:
        for name in tuple(sys.modules):
            if name == module_name or name.startswith(f"{module_name}."):
                sys.modules.pop(name, None)
