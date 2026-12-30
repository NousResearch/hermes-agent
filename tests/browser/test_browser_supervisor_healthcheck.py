"""Unit tests for _SupervisorRegistry cache-hit healthcheck.

Verifies that get_or_start() reuses a healthy cached supervisor and replaces
one with no thread or loop. Avoids a real Chrome — the only thing under test
is the registry's cache decision.
"""

from __future__ import annotations

import threading
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from browser import supervisor as bs
from tools import browser_vault_tool

# The real check, bound onto the stand-ins below (the stub fixture replaces CDPSupervisor).
_is_healthy = bs.CDPSupervisor.is_healthy


class _FakeLoop:
    def __init__(self, running: bool) -> None:
        self._running = running

    def is_running(self) -> bool:
        return self._running


@pytest.fixture
def isolated_registry():
    """A fresh registry instance, independent of the global SUPERVISOR_REGISTRY."""
    return bs._SupervisorRegistry()


@pytest.fixture
def stub_cdp_supervisor(monkeypatch):
    """Replace CDPSupervisor in the module so recreate paths don't touch Chrome.

    Returns a callable that reads the last-constructed fake out.
    """
    created: list[SimpleNamespace] = []

    class _StubSupervisor:
        is_healthy = _is_healthy

        def __init__(self, *, task_id, cdp_url, dialog_policy, dialog_timeout_s):
            self.task_id = task_id
            self.cdp_url = cdp_url
            self.dialog_policy = dialog_policy
            self.dialog_timeout_s = dialog_timeout_s
            # Healthy by default — real thread, running "loop".
            hold = threading.Event()
            self._thread = threading.Thread(target=hold.wait, daemon=True)
            self._thread.start()
            self._thread_release = hold.set  # type: ignore[attr-defined]
            self._loop = _FakeLoop(True)
            self.start_called = False
            self.stop_called = False
            created.append(self)

        def start(self, timeout: float = 15.0) -> None:
            self.start_called = True

        def stop(self) -> None:
            self.stop_called = True
            # Release the parked thread so the process exits cleanly.
            release = getattr(self, "_thread_release", None)
            if release is not None:
                release()

    monkeypatch.setattr(bs, "CDPSupervisor", _StubSupervisor)
    yield created
    # Teardown: release any parked threads in stubs the test left behind.
    for s in created:
        release = getattr(s, "_thread_release", None)
        if release is not None:
            release()


def test_cache_hit_returns_same_instance_when_healthy(
    isolated_registry, stub_cdp_supervisor
):
    """Sanity: healthy cached supervisor is returned without recreate."""
    first = isolated_registry.get_or_start(task_id="t1", cdp_url="http://h/1")
    second = isolated_registry.get_or_start(task_id="t1", cdp_url="http://h/1")
    assert first is second
    # Only one CDPSupervisor was ever constructed.
    assert len(stub_cdp_supervisor) == 1
    first.stop()


def test_missing_thread_and_loop_attrs_trigger_recreate(
    isolated_registry, stub_cdp_supervisor
):
    """Defensive: None _thread or None _loop counts as unhealthy."""
    cdp_url = "http://h/4"
    broken = SimpleNamespace(
        cdp_url=cdp_url,
        _thread=None,
        _loop=None,
        stop=lambda: None,
    )
    broken.is_healthy = MethodType(_is_healthy, broken)
    isolated_registry._by_task["t4"] = broken

    fresh = isolated_registry.get_or_start(task_id="t4", cdp_url=cdp_url)
    assert fresh is not broken
    assert isolated_registry._by_task["t4"] is fresh
    fresh.stop()


@pytest.mark.parametrize(
    ("thread_alive", "loop_running", "expected"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_is_healthy_needs_live_thread_and_running_loop(thread_alive, loop_running, expected):
    supervisor = SimpleNamespace(_thread=SimpleNamespace(is_alive=lambda: thread_alive), _loop=_FakeLoop(loop_running))
    assert _is_healthy(supervisor) is expected


def test_vault_reattaches_a_dead_registered_supervisor():
    """A supervisor whose thread died (gave up reconnecting / crashed) must not serve a vault fill:
    the vault re-attaches to the task's session CDP endpoint instead."""
    cdp_url = "ws://example.com:9222/devtools/browser/abc"
    dead = bs.CDPSupervisor(task_id="t", cdp_url=cdp_url)
    dead._thread = threading.Thread(target=lambda: None)
    dead._thread.start()
    dead._thread.join()

    with patch("browser.session.session_for_task", return_value={"cdp_url": cdp_url}), \
         patch("browser.session_cdp.get_dialog_policy_config", return_value=("must_respond", 5.0)), \
         patch("browser.supervisor.SUPERVISOR_REGISTRY") as reg:
        reg.get.return_value = dead
        got = browser_vault_tool._ensure_supervisor("t")
    assert got is reg.get_or_start.return_value
    reg.get_or_start.assert_called_once_with(task_id="t", cdp_url=cdp_url,
                                             dialog_policy="must_respond", dialog_timeout_s=5.0)
