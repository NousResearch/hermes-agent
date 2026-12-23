"""Unattended plugin updates follow a per-source policy (``plugins.auto_apply_sources``).

Before, one profile-wide ``plugins.auto_apply`` decided every unattended update: an administrator
could not let plugins from an internal Git server update on their own while public ones waited for a
person. Now the first rule matching a plugin's source decides, a plugin no rule matches follows
``plugins.auto_apply``, and the deciding rule is named. The policy is re-read under the plugin's
update lock, so a rule that turns a source manual during a check still stops the update.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

from hermes_cli import plugins_cadence
from hermes_cli.plugins_auto_update import ManualBySource, unattended_gate

RULES = [{"match": "git.corp.example/*", "auto_apply": True}, {"match": "github.com/*", "auto_apply": False}]


def _config(rules, auto_apply=False):
    values = {"auto_apply": auto_apply, "auto_apply_sources": rules, "auto_update_check_hours": 24}
    return lambda _section, key: values.get(key)


def _row(name):
    return SimpleNamespace(name=name, klass="git", update_available=True, current="a" * 40, latest="b" * 40,
                           needs_fixing=None, reason=None, min_hermes=None, to_json=lambda: {"name": name})


def _seed(home: Path) -> Path:
    plugins = home / "plugins"
    for name in ("internal", "public", "unlisted"):
        (plugins / name).mkdir(parents=True)
    (plugins / ".install-metadata.json").write_text(json.dumps({
        "internal": {"pinned": False, "revision": "a" * 40, "source": "https://git.corp.example/tools/internal.git"},
        "public": {"pinned": False, "revision": "a" * 40, "source": "git@github.com:acme/public.git"},
        "unlisted": {"pinned": False, "revision": "a" * 40, "source": "https://gitlab.com/x/unlisted"},
    }), encoding="utf-8")
    return plugins


def test_one_scheduled_check_moves_only_the_sources_its_rules_allow(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins = _seed(home)
    applied = []

    plugins_cadence.run_scheduled_check(
        run_checks_fn=lambda _dir: [_row("internal"), _row("public"), _row("unlisted")],
        plugins_dir=plugins, apply_updates_fn=lambda name: applied.append(name) or True,
        log=logging.getLogger("test"), config_get=_config(RULES))

    assert applied == ["internal"]  # the rule allowed it; public's rule and the switch (unlisted) did not
    notices = json.loads((home / "plugin-update-checks" / "auto-apply.json").read_text(encoding="utf-8"))
    assert notices.get("public", [None])[0] == "manual"  # told once, with the rule that decided
    assert "unlisted" not in notices  # auto-update off and no rule: silent, as before source rules


def test_a_rule_changed_during_the_check_still_stops_the_update_under_the_lock(tmp_path, monkeypatch):
    from hermes_cli import plugins_auto_update

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins = _seed(home)
    monkeypatch.setattr(plugins_auto_update, "source_policy",
                        lambda record, config_get=None: plugins_auto_update.SourcePolicy(
                            False, "plugins.auto_apply_sources[0] (git.corp.example/*)", True))
    try:
        unattended_gate("internal", plugins / "internal")
    except ManualBySource as exc:
        assert "plugins.auto_apply_sources[0]" in str(exc) and "hermes plugins update internal" in str(exc)
    else:
        raise AssertionError("the gate let an update through that its source rule keeps manual")
