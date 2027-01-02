"""``bots.desktop.runtime`` loads against a v0.23.6-cached ``hermes_cli._subprocess_compat``."""

from __future__ import annotations

import importlib
import sys
import types

from bots import desktop as bot_desktop
import hermes_cli


def test_bot_desktop_runtime_imports_against_v0236_subprocess_compat(monkeypatch):
    current = importlib.import_module("bots.desktop.runtime")
    monkeypatch.setattr(bot_desktop, "runtime", current)
    monkeypatch.delitem(sys.modules, "bots.desktop.runtime")

    real_compat = importlib.import_module("hermes_cli._subprocess_compat")
    legacy = types.ModuleType("hermes_cli._subprocess_compat")
    for name, value in vars(real_compat).items():
        if name != "reap_in_background":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "hermes_cli._subprocess_compat", legacy)
    monkeypatch.setattr(hermes_cli, "_subprocess_compat", legacy)

    runtime = importlib.import_module("bots.desktop.runtime")

    assert runtime.reap_in_background(object()) is None
