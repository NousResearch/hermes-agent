"""Plugins a plugin requires are resolved from the installed trees before anything is enabled.

Real manifests in a temp HERMES_HOME, the real ``hermes plugins enable/remove`` commands and the real
Desktop/dashboard entry points; only PM's admission (which builds the Python environment) is replaced by
a recorder, and the catalog by a fixture table.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from hermes_cli import plugin_prerequisites as prereq
from hermes_cli import plugins_cmd
from hermes_constants import get_hermes_home


def _plugin(name: str, requires=(), *, manifest_name: str | None = None) -> Path:
    path = get_hermes_home() / "plugins" / name
    path.mkdir(parents=True)
    manifest = {"name": manifest_name or name.split("/")[-1], "version": "1.0.0", "manifest_version": 2}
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
    monkeypatch.setattr("hermes_cli.plugins_activation.activate_plugin_now", lambda *a, **k: {})
    return calls


def _no_catalog(name: str):
    raise AssertionError(f"catalog consulted for {name}: installed trees must answer")


def test_refusals_happen_before_anything_is_enabled(admissions, monkeypatch):
    """A cycle, an unreviewed package claiming a missing prerequisite's name, and a prerequisite found
    nowhere all refuse the enable before PM admission; so does a pending prerequisite with nobody to
    approve it. A nested plugin satisfies its full key, and a bare leaf in plugins.enabled (which the
    loader ignores for a nested plugin) does not count as on."""
    _plugin("cyc-a", ["cyc-b"])
    _plugin("cyc-b", ["cyc-a"])
    _plugin("alpha", ["beta"])
    _plugin("lookalike", manifest_name="beta")  # custom source, no catalog record
    _plugin("gamma", ["ghost"])
    _plugin("delta", ["team/tbeta"])
    _plugin("team/tbeta", manifest_name="team-tbeta")
    _enabled("tbeta")  # the leaf of team/tbeta: not what the loader matches
    monkeypatch.setattr(prereq, "_live_catalog_entry", lambda name: None)

    assert "lookalike" in prereq.plan_prerequisites("alpha").problems[0]
    assert "cyc-a -> cyc-b -> cyc-a" in prereq.plan_prerequisites("cyc-a").problems[0]
    assert "not in the Hermes catalog" in prereq.plan_prerequisites("gamma").problems[0]
    nested = prereq.plan_prerequisites("delta")
    assert not nested.problems and [(s.key, s.action) for s in nested.steps] == [("team/tbeta", prereq.Action.ENABLE)]
    for root in ("cyc-a", "alpha", "gamma"):
        with pytest.raises(SystemExit):
            plugins_cmd.cmd_enable(root)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable("delta")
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


def test_desktop_toggle_and_remove_follow_the_reviewed_plan(admissions, monkeypatch):
    """The Desktop/dashboard toggle returns the plan instead of enabling the plugin alone, applies it
    only with that plan's approval (a stale approval is refused), and a disable or remove of a
    prerequisite reports the plugins that need it until the user confirms. The approval is bound to what
    the plan showed: once the prerequisite asks for a capability the shown plan did not list, the old
    approval is refused and the new plan is asked; approving it grants that capability, and the
    prerequisite's restart warning survives the combined activation."""
    _plugin("alpha", ["beta"])
    beta = _plugin("beta")
    _enabled()
    monkeypatch.setattr(prereq, "_live_catalog_entry", _no_catalog)

    first = plugins_cmd.dashboard_set_agent_plugin_enabled("alpha", enabled=True)
    assert first["prerequisites_required"] and first["ok"] is False and admissions == []
    plan = first["prerequisites"]
    assert [s["key"] for s in plan["steps"]] == ["beta"] and plan["approval"].startswith("enable:beta@")
    assert plugins_cmd.dashboard_set_agent_plugin_enabled(
        "alpha", enabled=True, approve_prerequisites="enable:other")["prerequisites_required"]

    manifest = yaml.safe_load((beta / "plugin.yaml").read_text(encoding="utf-8"))
    (beta / "plugin.yaml").write_text(yaml.safe_dump({**manifest, "capabilities": ["tools.override"]}), encoding="utf-8")
    changed = plugins_cmd.dashboard_set_agent_plugin_enabled("alpha", enabled=True, approve_prerequisites=plan["approval"])
    assert changed["prerequisites_required"] and admissions == []
    assert "tools.override" in changed["prerequisites"]["steps"][0]["adds"]

    monkeypatch.setattr("hermes_cli.plugins_activation.activate_plugin_now",
                        lambda name, **_k: {"restart_required": name == "beta"})
    done = plugins_cmd.dashboard_set_agent_plugin_enabled(
        "alpha", enabled=True, approve_prerequisites=changed["prerequisites"]["approval"])
    assert done["ok"] and done["prerequisites_enabled"] == ["beta"]
    assert done["restart_required"] and done["prerequisites_restart_required"] == ["beta"]
    assert len(admissions) == 1 and {"alpha", "beta"} <= admissions[0]
    from hermes_cli.plugin_capabilities import granted_capabilities
    assert "tools.override" in granted_capabilities("beta")

    _enabled("alpha", "beta")
    held = plugins_cmd.dashboard_set_agent_plugin_enabled("beta", enabled=False)
    assert held["ok"] is False and held["dependents"] == ["alpha"]
    removal = plugins_cmd.dashboard_remove_user_plugin("beta")
    assert removal["ok"] is False and removal["dependents"] == ["alpha"] and beta.is_dir()
    assert plugins_cmd.dashboard_remove_user_plugin("beta", confirm_dependents=True)["ok"] and not beta.exists()


def test_catalog_chain_settles_and_updates_compare_installed_requirements(admissions, monkeypatch):
    """A chain of catalog prerequisites deeper than one placement per round still settles (each placement
    re-reads the completed graph), and an update whose staged manifest requires a plugin the installed
    revision did not is refused unless confirmed, while the plan keeps reading the installed tree."""
    _plugin("root", ["c1"])
    _enabled()
    chain = {"c1": ["c2"], "c2": ["c3"], "c3": ["c4"], "c4": ["c5"], "c5": []}
    caps = SimpleNamespace(provides_tools=(), provides_hooks=(), provides_middleware=(), requires_env=())
    lookup = {n: SimpleNamespace(name=n, tier="community", sha=f"{i}" * 40, capabilities=caps)
              for i, n in enumerate(chain, 1)}
    placed: list[tuple[str, str]] = []

    def place(_console, steps):
        for step in steps:
            placed.append((step.key, step.pin))
            _plugin(step.key, chain[step.key])
    monkeypatch.setattr(prereq, "_place_catalog_prerequisites", place)
    keys = prereq.settle_prerequisites(_Console(), "root", interactive=True,
                                       catalog_lookup=lookup.get, ask=lambda _p: True)
    assert set(keys) == set(chain) and placed == [(n, lookup[n].sha) for n in chain]

    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired
    target = get_hermes_home() / "plugins" / "root"
    staged = {"name": "root", "requires_plugins": ["c1", "newdep"]}
    asked: list[list[str]] = []
    gate = prereq.requirements_gate("root", target, lambda added: asked.append(added) or False)
    with pytest.raises(RepinConsentRequired) as refused:
        gate(staged, target)
    assert refused.value.delta == {"requires_plugins": ["newdep"]} and asked == [["newdep"]]
    prereq.requirements_gate("root", target, lambda _added: True)(staged, target)
    assert [d["id"] for d in prereq.required_entries(target)] == ["c1"]


class _Console:
    def print(self, *_a, **_k) -> None:
        pass
