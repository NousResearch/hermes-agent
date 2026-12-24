"""Background MCP discovery does not block startup when a server hangs."""

from __future__ import annotations

import sys
import threading
import time
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest

from hermes_cli import mcp_startup


def _mod(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.fixture(autouse=True)
def _reset_mcp_startup_state():
    """Ensure each test starts with a clean discovery thread state."""
    saved_started = mcp_startup._mcp_discovery_started
    saved_thread = mcp_startup._mcp_discovery_thread
    mcp_startup._mcp_discovery_started = set()
    mcp_startup._mcp_discovery_thread = {}
    yield
    thread = mcp_startup._current_home_thread()
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)
    mcp_startup._mcp_discovery_started = saved_started
    mcp_startup._mcp_discovery_thread = saved_thread


def test_acp_background_discovery_does_not_block_startup(monkeypatch):
    """start_background_mcp_discovery must return immediately even if discovery hangs."""
    block = threading.Event()

    def _blocking_discover():
        block.wait(timeout=5.0)

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.config",
        _mod(
            "hermes_cli.config",
            read_raw_config=lambda: {"mcp_servers": {"slow": {"url": "https://mcp.example.test"}}},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "tools.mcp.auth",
        _mod("tools.mcp.auth", suppress_interactive_oauth=lambda: nullcontext()),
    )
    monkeypatch.setitem(
        sys.modules,
        "tools.mcp.manager",
        _mod("tools.mcp.manager", discover_mcp_tools=_blocking_discover),
    )

    start = time.monotonic()
    mcp_startup.start_background_mcp_discovery(
        logger=SimpleNamespace(debug=lambda *_a, **_k: None),
        thread_name="test-acp-discovery",
    )
    elapsed = time.monotonic() - start

    assert elapsed < 0.2, f"start_background_mcp_discovery blocked for {elapsed:.3f}s"
    thread = mcp_startup._current_home_thread()
    assert thread is not None
    assert thread.is_alive()
    block.set()
    thread.join(timeout=2.0)
