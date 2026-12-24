"""Bionic (Android/Termux) uv operations get a longer wall-clock budget."""
from __future__ import annotations

from types import SimpleNamespace


def test_bionic_uv_operations_get_a_longer_deadline(monkeypatch):
    from pm import environment

    monkeypatch.setattr("pm.store.current_target", lambda: "linux-arm64-bionic")
    assert environment._operation_timeout(1800) == 7200
    assert environment._operation_timeout(9000) == 9000
    assert environment._operation_timeout(120) == 120  # short probes keep their cap

    monkeypatch.setattr("pm.store.current_target", lambda: "linux-arm64")
    assert environment._operation_timeout(1800) == 1800

    monkeypatch.setattr("pm.store.current_target", lambda: "win32-x64")
    assert environment._operation_timeout(1800) == 1800


def test_uv_run_applies_the_bionic_budget(tmp_path, monkeypatch):
    from pm import environment

    monkeypatch.setattr("pm.store.current_target", lambda: "linux-arm64-bionic")
    seen = {}

    def fake_run(command, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(environment.subprocess, "run", fake_run)
    uv = environment.PythonEnvironment(
        uv=tmp_path / "uv", python=tmp_path / "python", destination=tmp_path / "venv",
        cache=tmp_path / "cache", env={"PATH": ""},
    )
    uv._run(["sync"], cwd=tmp_path, timeout=1800)
    assert seen["timeout"] == 7200
