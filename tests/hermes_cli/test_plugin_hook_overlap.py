"""Overlapping ``pre_tool_call`` fires: a guard busy with one call must not refuse another.

A skipped ``pre_tool_call`` refuses the tool, so a call must not be taken for a repeat of one still
inside the callback. Calls can arrive with no id (the hermes-tools MCP bridge) or with an id that
repeats across agents, and both must reach the guard.

The guard is the bundled ``security-guidance`` plugin's real handler, in block mode, with benign
arguments so it never refuses on its own. A barrier inside the guard holds both calls in it at once.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

from hermes_cli.plugins import PluginManager

_PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "security-guidance"


def _load_security_guidance_handler():
    """The bundled plugin's own ``pre_tool_call`` handler, loaded the way its test file loads it."""
    if "hermes_plugins" not in sys.modules:
        ns = types.ModuleType("hermes_plugins")
        ns.__path__ = []
        sys.modules["hermes_plugins"] = ns
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.security_guidance_overlap",
        _PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hermes_plugins.security_guidance_overlap"
    mod.__path__ = [str(_PLUGIN_DIR)]
    sys.modules[mod.__name__] = mod
    spec.loader.exec_module(mod)
    return mod._on_pre_tool_call


@pytest.fixture(autouse=True)
def _block_mode(monkeypatch):
    monkeypatch.setenv("SECURITY_GUIDANCE_BLOCK", "1")
    monkeypatch.delenv("SECURITY_GUIDANCE_DISABLE", raising=False)


@pytest.mark.parametrize("ids", [
    {},
    {"turn_id": "turn-1"},
    {"session_id": "s1", "turn_id": "turn-1", "tool_call_id": "call_0"},
], ids=["no-ids", "turn-only", "repeated-call-id"])
def test_overlapping_pre_tool_calls_are_never_refused_as_repeats(monkeypatch, ids):
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 10.0)
    handler = _load_security_guidance_handler()
    both_inside = threading.Barrier(2)

    def guard(**kwargs):
        both_inside.wait(timeout=5.0)  # passes only while the two calls overlap
        return handler(**kwargs)

    mgr = PluginManager()
    mgr._hooks["pre_tool_call"] = [guard]
    results = []

    def fire():
        results.append(mgr.invoke_hook("pre_tool_call", tool_name="terminal",
                                       args={"command": "git status"}, **ids))

    threads = [threading.Thread(target=fire, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15.0)

    assert results == [[], []]
