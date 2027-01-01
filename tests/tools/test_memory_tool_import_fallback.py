"""Regression tests for memory-tool import fallbacks."""

import builtins
import importlib
import sys

from tools.registry import registry


def test_memory_tool_imports_without_fcntl(monkeypatch, tmp_path):
    original = sys.modules["tools.memory_tool"]
    fcntl_before = original.fcntl
    previous = registry.snapshot_registration("memory")

    try:
        with monkeypatch.context() as patched:
            original_import = builtins.__import__

            def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "fcntl":
                    raise ImportError("simulated missing fcntl")
                return original_import(name, globals, locals, fromlist, level)

            registry.deregister("memory")
            patched.delitem(sys.modules, "tools.memory_tool")
            patched.setattr(builtins, "__import__", fake_import)

            memory_tool = importlib.import_module("tools.memory_tool")
            patched.setattr(memory_tool, "get_memory_dir", lambda: tmp_path)

            store = memory_tool.MemoryStore(memory_char_limit=200, user_char_limit=200)
            store.load_from_disk()
            result = store.add("memory", "fact learned during import fallback test")

            assert memory_tool.fcntl is None
            assert registry.get_entry("memory") is not None
            assert result["success"] is True
    finally:
        # The fallback import re-registered ``memory`` under a fresh entry and rebound the
        # package attribute that ``memory_tool_store`` reads when acquiring its file lock.
        sys.modules["tools.memory_tool"] = original
        setattr(sys.modules["tools"], "memory_tool", original)
        current = registry.snapshot_registration("memory")
        if current is not None:
            registry.restore_registration("memory", current, previous)

    # Nothing from the simulated import may survive into later tests in the same process.
    assert importlib.import_module("tools.memory_tool") is original
    assert getattr(sys.modules["tools"], "memory_tool") is original
    assert original.fcntl is fcntl_before
    assert registry.snapshot_registration("memory") is previous
