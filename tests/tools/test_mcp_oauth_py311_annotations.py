"""Regression test for #160188: tools.mcp.oauth must import cleanly on Python 3.11/3.12."""

import importlib


def test_tools_mcp_oauth_imports_cleanly():
    mod = importlib.import_module("tools.mcp.oauth")
    assert hasattr(mod, "_paste_callback_reader")
