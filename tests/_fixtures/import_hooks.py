"""Run a callback on a module now if it is imported, else as soon as it is.

Root-conftest autouse fixtures used to ``import`` every product module they patch, so each
per-file pytest process paid for ``agent.moa_loop``, ``hermes_cli.plugins`` and friends even
when the test file never touched them. ``when_imported`` keeps each fixture's reach without that
cost: a module already in ``sys.modules`` is handed to the callback at once (as the eager import
did), and a module created later in the test, by the test or the code it drives, is handed over
right after its body executes, before any importer can bind names from it.

Pending callbacks are registered through the test's ``monkeypatch``, so they stay armed exactly as
long as the patches they apply: until ``monkeypatch`` undoes them. ``importlib.reload`` does not
re-fire them (on an eagerly imported module a reload also discarded the fixture's patch).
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
    """Meta-path entry that wraps the loader of each new module created under a watched name."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        #: ``(name, token) -> callback``; each entry is owned (added and removed) by a test's ``monkeypatch``.
        self.pending: dict[tuple[str, object], Callback] = {}

    def watches(self, name: str) -> bool:
        with self.lock:
            return any(key[0] == name for key in self.pending)

    def find_spec(self, fullname, path, target=None):
        # ``target`` is set only by importlib.reload: that module already got its callbacks.
        if target is not None or not self.watches(fullname):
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
        with self.lock:
            due = [callback for key, callback in self.pending.items() if key[0] == name]
        module = sys.modules.get(name, module)
        failure = None
        for callback in due:  # one fixture's failing patch must not skip the others'
            try:
                callback(module)
            except BaseException as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            raise failure


_FINDER = _PostImportFinder()
sys.meta_path.insert(0, _FINDER)


def when_imported(monkeypatch: pytest.MonkeyPatch, name: str, callback: Callback) -> None:
    """Per test: patch module *name* now if imported, and each module created under that name until
    *monkeypatch* undoes (a ``patch.dict(sys.modules)`` exit drops a module first imported inside it,
    and the next import must be patched again). *callback* should patch through *monkeypatch*."""
    module = _imported(name)
    if module is not None:
        callback(module)
        if name in sys.modules:
            return
    monkeypatch.setitem(_FINDER.pending, (name, object()), callback)


def _imported(name: str) -> ModuleType | None:
    """The module object for *name*: in ``sys.modules``, or still bound on its parent package after a
    ``patch.dict(sys.modules)`` exit dropped it (``from pkg import name`` keeps returning that one)."""
    module = sys.modules.get(name)
    if module is not None:
        return module
    parent, _, child = name.rpartition(".")
    bound = getattr(sys.modules.get(parent), child, None) if parent else None
    return bound if isinstance(bound, ModuleType) and bound.__name__ == name else None
