"""Plugins a plugin requires are resolved from the installed trees before anything is enabled.

Real manifests in a temp HERMES_HOME, the real ``hermes plugins enable/remove`` commands; only PM's
admission (which builds the Python environment) is replaced by a recorder, and the catalog lookup by
a fixture table.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import hermes_yaml as yaml
from hermes_cli import plugin_prerequisites as prereq
from hermes_cli import plugins_cmd
from hermes_constants import get_hermes_home


def _plugin(name: str, requires=(), *, manifest_name: str | None = None) -> Path:
    path = get_hermes_home() / "plugins" / name
    path.mkdir(parents=True)
    manifest = {"name": manifest_name or name, "version": "1.0.0", "manifest_version": 2}
    if requires:
        manifest["requires_plugins"] = list(requires)
    (path / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (path / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    return path


def _enabled(*names: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": list(names), "disabled": []}}), encoding="utf-8")


@pytest.fixture
def admissions(monkeypatch):
    calls: list[set] = []
    monkeypatch.setattr(plugins_cmd, "_admit_and_save_plugin_sets",
                        lambda enabled, disabled, **_kw: calls.append(set(enabled)))
    monkeypatch.setattr(plugins_cmd, "_enable_consent", lambda *a, **k: None)
    monkeypatch.setattr(plugins_cmd, "_toggle_plugin_toolset", lambda *a, **k: None)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: True)
    monkeypatch.setattr("hermes_cli.plugins_activation.report_activation", lambda *a, **k: None)
    return calls


def _no_catalog(name: str):
    raise AssertionError(f"catalog consulted for {name}: installed trees must answer")


def test_cycles_and_lookalikes_refuse_before_anything_is_enabled(admissions, monkeypatch):
    """A requirement cycle, and an unreviewed package claiming a missing prerequisite's name, both
    refuse the enable; PM admission is never reached, so nothing is partially enabled."""
    _plugin("cyc-a", ["cyc-b"])
    _plugin("cyc-b", ["cyc-a"])
    _plugin("alpha", ["beta"])
    _plugin("lookalike", manifest_name="beta")  # custom source, no catalog record
    _enabled()
    monkeypatch.setattr(prereq, "_live_catalog_entry", lambda name: None)

    plan = prereq.plan_prerequisites("alpha")
    assert plan.problems and "lookalike" in plan.problems[0] and not plan.steps
    for root in ("cyc-a", "alpha"):
        with pytest.raises(SystemExit):
            plugins_cmd.cmd_enable(root)
    assert "cyc-a -> cyc-b -> cyc-a" in prereq.plan_prerequisites("cyc-a").problems[0]
    assert admissions == []


def test_approved_prerequisites_enable_in_one_admission_and_removal_names_dependents(admissions, monkeypatch):
    """The resolver reads the installed trees (never the catalog) and enables an approved prerequisite
    in the same admission as the plugin; a decline enables nothing. Removing that prerequisite later
    names the plugin that needs it and can be cancelled. Optional requirements never block."""
    _plugin("alpha", ["beta", {"id": "extra", "optional": True}])
    beta = _plugin("beta")
    _enabled()
    monkeypatch.setattr(prereq, "_live_catalog_entry", _no_catalog)

    answers = iter([False, True])
    monkeypatch.setattr(plugins_cmd, "_ask_yes", lambda _prompt, reader=input: next(answers))
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable("alpha")
    assert admissions == []

    plugins_cmd.cmd_enable("alpha")
    assert len(admissions) == 1 and {"alpha", "beta"} <= admissions[0]

    _enabled("alpha", "beta")
    assert prereq.enabled_dependents("beta") == ["alpha"]
    assert prereq.plan_prerequisites("alpha").optional == ("extra",)
    monkeypatch.setattr(plugins_cmd, "_ask_yes", lambda _prompt, reader=input: False)
    from hermes_cli.plugins_cmd_remove import cmd_remove
    cmd_remove("beta")
    assert beta.is_dir()
