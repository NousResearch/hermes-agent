"""Doctor flags NumPy >= 2.4 on pre-x86-64-v2 CPUs without importing NumPy (regression for #171760)."""

from __future__ import annotations

import importlib.metadata

import hermes_platform.host.facts as host_facts
from hermes_cli import doctor_platform


def test_doctor_flags_numpy_2_4_plus_on_pre_x86_64_v2_cpu(monkeypatch) -> None:
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.5.4" if name == "numpy" else "0.0")
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert len(issues) == 1
    assert "2.3.5" in issues[0]


def test_doctor_accepts_numpy_2_3_5_on_pre_x86_64_v2_cpu(monkeypatch) -> None:
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.3.5" if name == "numpy" else "0.0")
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert issues == []


def test_doctor_skips_cpu_numpy_check_when_x86_64_v2_supported(monkeypatch) -> None:
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: True)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.5.4" if name == "numpy" else "0.0")
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert issues == []
