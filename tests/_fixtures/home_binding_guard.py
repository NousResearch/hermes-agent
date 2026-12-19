"""Fail a test that leaves a stand-in ``get_hermes_home`` bound in some loaded module.

``monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp)`` restores only the
attribute on ``hermes_constants``. Any module first imported while the stand-in was live did
``from hermes_constants import get_hermes_home`` and keeps the test's lambda for the rest of the
process, so later tests in the same worker read and write a finished test's temp home (the pooled
CI shard red fixed in #172083). Tests select a home through ``HERMES_HOME`` (``setenv``) or the
``hermes_home`` fixture instead; ``get_hermes_home`` reads it on every call.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import NonCallableMock

import pytest

_NAME = "get_hermes_home"


@contextmanager
def bound_hermes_home(path: str | Path) -> Iterator[Path]:
    """Bind ``get_hermes_home()`` to ``path`` the way a profile scope does (context-local override).

    The in-``with`` stand-in for ``patch("hermes_constants.get_hermes_home", return_value=path)``:
    ``HERMES_HOME`` and the process home stay untouched, and nothing can capture a fake function.
    """
    import hermes_constants

    token = hermes_constants.set_hermes_home_override(path)
    try:
        yield Path(path)
    finally:
        hermes_constants.reset_hermes_home_override(token)


@pytest.fixture
def stub_get_hermes_home(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Callable[[], Path]], None]]:
    """Replace ``get_hermes_home`` with ``fn`` everywhere it is bound, for tests that need it to fail.

    Only for behaviour ``HERMES_HOME`` cannot express (a lookup that raises). Patches
    ``hermes_constants`` and every loaded module's binding, and rebinds any module that imported the
    stub during the test, so the ``check_get_hermes_home_bindings`` teardown guard stays quiet.
    """
    import hermes_constants

    real = hermes_constants.get_hermes_home
    installed: list[Callable[[], Path]] = []

    def install(fn: Callable[[], Path]) -> None:
        installed.append(fn)
        for module in list(sys.modules.values()):
            namespace = getattr(module, "__dict__", None)
            if isinstance(namespace, dict) and namespace.get(_NAME) is real:
                monkeypatch.setattr(module, _NAME, fn)

    yield install
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if isinstance(namespace, dict) and any(namespace.get(_NAME) is fn for fn in installed):
            namespace[_NAME] = real


def _is_test_stand_in(value: object) -> bool:
    # Production re-exports (web_routers' ``late(...)`` proxies, sessions_cmd's own wrapper) are
    # defined outside tests/; only a mock or a function a test module defined is a leak.
    if isinstance(value, NonCallableMock):
        return True
    owner = getattr(value, "__module__", None) or ""
    leaf = owner.rpartition(".")[2]
    return owner == "conftest" or owner.startswith("tests.") or leaf.startswith("test_") or leaf == "conftest"


def check_get_hermes_home_bindings(item: pytest.Item) -> None:
    """Rebind leaked stand-ins to the real function, then fail ``item`` naming each module."""
    real = sys.modules.get("hermes_constants")
    real_fn = getattr(real, _NAME, None) if real is not None else None
    if real_fn is None:
        return
    leaked: list[str] = []
    for name, module in list(sys.modules.items()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        value = namespace.get(_NAME)
        if value is None or value is real_fn or getattr(value, "__module__", None) == name:
            continue  # a module's own definition (a test helper of that name included) is not a leak
        if not _is_test_stand_in(value):
            continue
        leaked.append(f"{name} (bound {getattr(value, '__qualname__', type(value).__name__)})")
        namespace[_NAME] = real_fn
    if leaked:
        pytest.fail(
            f"{item.nodeid} left a test stand-in for hermes_constants.get_hermes_home bound in: "
            + ", ".join(sorted(leaked))
            + ". Patching hermes_constants.get_hermes_home leaks into every module imported during the "
            "test (monkeypatch restores only hermes_constants). Use monkeypatch.setenv('HERMES_HOME', ...) "
            "or the hermes_home fixture instead.",
            pytrace=False,
        )
