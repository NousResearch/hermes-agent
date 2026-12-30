"""Plugin-update guidance must name the profile that produced it.

A bare ``hermes ...`` follows the sticky ``active_profile`` file, so a notice raised by profile
``writer`` (gateway tick, cron, dashboard) that says ``hermes plugins update X`` sends the user to
whatever profile is sticky — a different plugins directory, and a different database.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _profile_home(tmp_path: Path, name: str, *, sticky: str) -> Path:
    """A named profile home under a root whose sticky profile is *sticky*."""
    root = tmp_path / ".hermes"
    home = root / "profiles" / name
    home.mkdir(parents=True)
    (root / "active_profile").write_text(sticky + "\n", encoding="utf-8")
    return home


def test_an_auto_apply_notice_names_the_profile_that_raised_it(tmp_path, monkeypatch):
    from hermes_cli import plugins_cadence as cad

    monkeypatch.setenv("HERMES_HOME", str(_profile_home(tmp_path, "writer", sticky="mats")))
    outcomes = [
        {"name": "fresh", "status": "updated", "current": "1" * 40, "latest": "2" * 40, "detail": ""},
        {"name": "needs-deps", "status": "needs_review", "current": "3" * 40, "latest": "4" * 40,
         "detail": "The update declares new Python dependencies (acme-sdk)."},
        {"name": "broken", "status": "failed", "current": "5" * 40, "latest": "6" * 40,
         "detail": "git pull failed"},
    ]

    lines = [line for _outcome, line in cad._notice_lines(outcomes, {})]

    assert any("-p writer plugins auto-update off" in line for line in lines)
    assert any("-p writer plugins update needs-deps" in line for line in lines)
    assert any("-p writer plugins update broken" in line for line in lines)
    assert not any("`hermes plugins update" in line for line in lines)


def test_a_root_home_keeps_the_bare_command_a_bare_hermes_reaches(tmp_path, monkeypatch):
    """Nothing else is sticky, so the bare command already lands on this home: no selector noise."""
    from hermes_cli import plugins_cadence as cad

    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))

    lines = [line for _outcome, line in cad._notice_lines(
        [{"name": "wide", "status": "needs_review", "current": "1" * 40, "latest": "2" * 40,
          "detail": "held for review"}], {})]

    assert lines and "`hermes plugins update wide`" in lines[0]


def test_refusing_an_unattended_activation_names_the_profile(tmp_path, monkeypatch):
    from hermes_cli import plugins_cmd as pc
    from hermes_cli import plugins_transaction as tx
    from pm import plugin_declarations, workspace

    monkeypatch.setenv("HERMES_HOME", str(_profile_home(tmp_path, "writer", sticky="mats")))
    monkeypatch.setattr(plugin_declarations, "needs_workspace_member", lambda _decl: False)
    monkeypatch.setattr(workspace, "staged_plugin_active",
                        lambda path, _target: path.name == "staged")
    monkeypatch.setattr(pc, "_is_tty", lambda: False)

    target = tmp_path / "plugins" / "quiet"
    with pytest.raises(pc.PluginOperationError) as exc:
        tx.consent_turning_on(target, tmp_path / "staged", {"name": "quiet"}, interactive=True)

    assert "-p writer plugins update quiet" in str(exc.value)


def test_update_all_summary_names_the_profile_that_raised_it(tmp_path, monkeypatch):
    from hermes_cli.plugins_auto_update import summary_lines

    monkeypatch.setenv("HERMES_HOME", str(_profile_home(tmp_path, "writer", sticky="mats")))
    outcome = {"results": [{"name": "held", "status": "needs_review", "detail": ""}], "skipped": []}

    lines = summary_lines(outcome)

    assert any("-p writer plugins update <name>" in line for line in lines)
