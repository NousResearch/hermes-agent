"""``hermes_constants_scratch_detach`` spawns prune against a v0.23.6 ``_subprocess_compat``."""

from __future__ import annotations

import importlib
import sys
import types

import hermes_cli


def test_scratch_detach_spawn_prune_survives_v0236_subprocess_compat(tmp_path, monkeypatch):
    real_compat = importlib.import_module("hermes_cli._subprocess_compat")
    legacy = types.ModuleType("hermes_cli._subprocess_compat")
    for name, value in vars(real_compat).items():
        if name != "reap_in_background":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "hermes_cli._subprocess_compat", legacy)
    monkeypatch.setattr(hermes_cli, "_subprocess_compat", legacy)

    spawned: list[list[str]] = []
    monkeypatch.setattr(legacy, "popen_detached", lambda argv, **_kw: spawned.append(list(argv)) or object())

    monkeypatch.delitem(sys.modules, "hermes_constants_scratch_detach", raising=False)
    detach = importlib.import_module("hermes_constants_scratch_detach")

    detach.spawn_prune(tmp_path / "scratch", running_service=True)
    assert len(spawned) == 1
