"""Run a callback on a module now if it is imported, else the moment it first is.

Root-conftest autouse fixtures used to ``import`` every product module they patch, so each
per-file pytest process paid for ``agent.moa_loop``, ``hermes_cli.plugins``, ``hermes_cli.voice``
and friends even when the test file never touched them. ``when_imported`` keeps each fixture's
reach identical without that cost: a module already in ``sys.modules`` is handed to the callback
at once (as the eager import did), and one imported later, by the test or the code it drives, is
handed over right after its body executes, before any importer can bind names from it.

A pending callback fires at most once, for the first import of its name, and a per-test
registration is withdrawn at that fixture's teardown.
"""

from __future__ import annotations

import importlib.abc
import sys
import threading
from collections.abc import Callable
from types import ModuleType

import pytest

Callback = Callable[[ModuleType], None]


class _NotifyingLoader:
    """Runs the real loader, hands the module its real loader back, then fires the callbacks.

    A wrapper rather than a patched loader: pytest's assertion rewriter is one shared loader
    for every rewritten module (plugin packages such as hypothesis included).
    """

    def __init__(self, finder: _PostImportFinder, name: str, loader) -> None:
        self._finder, self._name, self._loader = finder, name, loader

    def __getattr__(self, attr):  # get_data, is_package, get_resource_reader, ... while the body runs
        return getattr(self._loader, attr)

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module: ModuleType) -> None:
        try:
            self._loader.exec_module(module)
        finally:
            if getattr(module, "__spec__", None) is not None and module.__spec__.loader is self:
                module.__spec__.loader = self._loader
            if getattr(module, "__loader__", None) is self:
                module.__loader__ = self._loader
        self._finder.fire(self._name, module)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Meta-path entry that wraps the loader of each watched name's first import."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, list[Callback]] = {}

    def add(self, name: str, callback: Callback) -> None:
        with self._lock:
            self._pending.setdefault(name, []).append(callback)

    def discard(self, name: str, callback: Callback) -> None:
        with self._lock:
            callbacks = self._pending.get(name)
            if callbacks and callback in callbacks:
                callbacks.remove(callback)
            if not callbacks:
                self._pending.pop(name, None)

    def find_spec(self, fullname, path, target=None):
        if fullname not in self._pending:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _NotifyingLoader(self, fullname, spec.loader)
        return spec

    def fire(self, name: str, module: ModuleType) -> None:
        with self._lock:
            callbacks = self._pending.pop(name, [])
        for callback in callbacks:
            callback(sys.modules.get(name, module))


_FINDER = _PostImportFinder()
sys.meta_path.insert(0, _FINDER)


def on_first_import(name: str, callback: Callback) -> None:
    """Session-wide: call *callback* with module *name* now if imported, else on its first import."""
    module = sys.modules.get(name)
    if module is not None:
        callback(module)
    else:
        _FINDER.add(name, callback)


def when_imported(request: pytest.FixtureRequest, name: str, callback: Callback) -> None:
    """Per-test ``on_first_import``: a callback still pending when the fixture tears down is dropped."""
    module = sys.modules.get(name)
    if module is not None:
        callback(module)
        return
    _FINDER.add(name, callback)
    request.addfinalizer(lambda: _FINDER.discard(name, callback))
