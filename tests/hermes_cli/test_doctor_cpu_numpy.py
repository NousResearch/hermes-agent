"""Doctor flags NumPy >= 2.4 on pre-x86-64-v2 CPUs without importing NumPy (regression for #171760)."""

from __future__ import annotations

import importlib.metadata

import hermes_platform.host.facts as host_facts
from hermes_cli import doctor_platform


def test_doctor_flags_numpy_2_4_plus_on_pre_x86_64_v2_cpu(monkeypatch) -> None:
    import pm.workspace as ws

    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.5.4" if name == "numpy" else "0.0")
    monkeypatch.setattr(ws, "enabled_plugin_entries", lambda skip_invalid_secondary=False: [])
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert len(issues) == 1
    assert "2.3.5" in issues[0]
    assert "hermes update" in issues[0]
    assert "hermes pm repair" not in issues[0]


def test_doctor_accepts_numpy_2_3_5_on_pre_x86_64_v2_cpu(monkeypatch) -> None:
    import pm.workspace as ws

    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.3.5" if name == "numpy" else "0.0")
    monkeypatch.setattr(ws, "enabled_plugin_entries", lambda skip_invalid_secondary=False: [])
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert issues == []


def test_doctor_flags_conflicting_plugin_on_pre_x86_64_v2_cpu(tmp_path, monkeypatch) -> None:
    import pm.workspace as ws

    plugin_dir = tmp_path / "modern-np"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text("name: modern-np\nversion: 1.0.0\n", encoding="utf-8")
    (plugin_dir / "pyproject.toml").write_text(
        '[project]\nname = "modern-np"\nversion = "1.0.0"\ndependencies = ["numpy>=2.4"]\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.3.5" if name == "numpy" else "0.0")
    monkeypatch.setattr(
        ws,
        "enabled_plugin_entries",
        lambda skip_invalid_secondary=False: [(tmp_path, "modern-np", plugin_dir)],
    )
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert len(issues) == 1
    assert "modern-np" in issues[0]
    assert "hermes plugins disable modern-np" in issues[0]


def test_doctor_skips_cpu_numpy_check_when_x86_64_v2_supported(monkeypatch) -> None:
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: True)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.5.4" if name == "numpy" else "0.0")
    issues: list[str] = []

    doctor_platform._check_cpu_numpy_compat(issues)

    assert issues == []
