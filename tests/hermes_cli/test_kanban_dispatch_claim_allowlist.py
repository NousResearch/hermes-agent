"""kanban.dispatch_profiles: per-home claim allowlist for shared boards (#110995).

On a board shared across Hermes homes (one kanban.db mounted in several
containers) every home's ``profile_exists("default")`` is True, so any home's
dispatcher could claim cards assigned to ``default``. The allowlist wraps the
same predicate consumed by the spawn gate and the spawnable telemetry, so a
foreign assignee lands in ``skipped_nonspawnable`` and does not keep the
gateway wake-up loop hot.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def test_allowlist_without_default_skips_default_card(kanban_home, all_assignees_spawnable):
    """Fail-closed: the allowlist is set and ``default`` is not on it, so the
    card is neither spawnable (wake-up telemetry) nor claimed (spawn gate),
    even though every profile exists locally."""
    (kanban_home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles:\n    - sage\n", encoding="utf-8",
    )
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        assert kbd.has_spawnable_ready(conn) is False
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]


def test_default_assignee_outside_allowlist_leaves_card_unassigned(
    kanban_home, all_assignees_spawnable,
):
    """Invariant: a ``default_assignee`` this home may not claim must not be
    persisted onto an unassigned shared-board card (no row write, no
    ``assigned`` event) — another home owns that card."""
    (kanban_home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles:\n    - sage\n  default_assignee: default\n",
        encoding="utf-8",
    )
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="unassigned card")
        res = kbd.dispatch_once(
            conn, dry_run=False, spawn_fn=lambda _t, _w, board=None: 4242,
            default_assignee="default",
        )
        task = kb.get_task(conn, tid)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert res.spawned == []
    assert res.auto_assigned_default == []
    assert task.assignee is None
    assert "assigned" not in kinds


def test_unset_allowlist_keeps_default_claimable(kanban_home, all_assignees_spawnable):
    """No key = upstream behaviour: any existing profile, ``default`` included."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="local card", assignee="default")
        assert kbd.has_spawnable_ready(conn) is True
        res = kbd.dispatch_once(conn, dry_run=True)
    assert [t for t, _a, _w in res.spawned] == [tid]
    assert res.skipped_nonspawnable == []


def test_profiles_import_failure_with_allowlist_claims_nothing(kanban_home, monkeypatch):
    """The gate could not be built (``hermes_cli.profiles`` unimportable) while
    an allowlist is configured: fail closed, claim nothing — a broken import
    state must not widen this home's claim scope to every assignee."""
    (kanban_home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles:\n    - sage\n", encoding="utf-8",
    )
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        monkeypatch.setitem(sys.modules, "hermes_cli.profiles", None)
        assert kbd.has_spawnable_ready(conn) is False
        assert kbd.dispatch_profile_allowlist_summary().startswith("none (fail-closed: profiles unavailable")
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]


def test_profiles_import_failure_without_allowlist_keeps_gate_disabled(kanban_home, monkeypatch):
    """No allowlist configured = gate disabled even when the profiles module
    cannot be imported (upstream behaviour unchanged)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="local card", assignee="default")
        monkeypatch.setitem(sys.modules, "hermes_cli.profiles", None)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert [t for t, _a, _w in res.spawned] == [tid]
    assert res.skipped_nonspawnable == []


def test_profiles_import_failure_without_allowlist_diagnostics_matches_dispatch(kanban_home, monkeypatch):
    """If imports fail without an allowlist, diagnostics must say 'any', not
    'fail-closed': the dispatcher still claims ready cards in this state."""
    with kbc.connect() as conn:
        kb.create_task(conn, title="local card", assignee="default")
        monkeypatch.setitem(sys.modules, "hermes_cli.profiles", None)
        assert kbd.has_spawnable_ready(conn) is True
        assert kbd.dispatch_profile_allowlist_summary() == "any"


@pytest.mark.parametrize("value", ["", None], ids=["empty_string", "bare_key"])
def test_present_blank_or_null_allowlist_skips_all_cards(
    kanban_home, all_assignees_spawnable, value, caplog,
):
    """A present key with no names must not fall back to unrestricted claims,
    and must say so once in the log so an upgraded home that copied the old
    ``dispatch_profiles: null`` example is not silently idle (#113620)."""
    rendered = "" if value is None else ' ""'
    (kanban_home / "config.yaml").write_text(
        f"kanban:\n  dispatch_profiles:{rendered}\n", encoding="utf-8",
    )
    with kbc.connect() as conn, caplog.at_level("WARNING", logger="hermes_cli.kanban_db"):
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]
    assert any("present but empty" in r.getMessage() and "omit the key" in r.getMessage()
               for r in caplog.records)


def test_allowlist_config_read_failure_skips_all_cards(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """A broken config read must not make this shared home claim every profile."""
    from hermes_cli import config_effective

    def raise_read_error(**_kwargs):
        raise OSError("config unavailable")

    monkeypatch.setattr(config_effective, "load_user_config_effective", raise_read_error)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]


@pytest.mark.parametrize("root, warm", [
    ("[1, 2]\n", None),
    ("[1, 2]\n", "effective"),
    ("[]\n", "raw"),
], ids=["cold", "cached", "raw_cache"])
def test_non_mapping_config_root_does_not_widen_claims(
    kanban_home, all_assignees_spawnable, root, warm, caplog,
):
    """A valid non-mapping YAML root must not become an absent dispatch
    allowlist, even if a non-strict read cached it as an empty mapping
    (``read_raw_config`` stores a falsy root such as ``[]`` as ``{}``)."""
    from hermes_cli.config import read_raw_config
    from hermes_cli.config_effective import load_user_config_effective

    (kanban_home / "config.yaml").write_text(root, encoding="utf-8")
    if warm:
        {"effective": load_user_config_effective, "raw": read_raw_config}[warm]()
    with kbc.connect() as conn, caplog.at_level("WARNING", logger="hermes_cli.kanban_db"):
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        assert kbd.has_spawnable_ready(conn) is False
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]
    assert kbd.dispatch_profile_allowlist_summary().startswith("none (fail-closed")
    assert any("root is not a mapping" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("section", [
    "kanban: \"corrupt\"\n",
], ids=["scalar_string"])
def test_non_mapping_kanban_section_skips_all_cards(
    kanban_home, all_assignees_spawnable, section, caplog,
):
    """A ``kanban`` section that parses into a non-mapping is present-but-unusable,
    not absent: it must fail closed like an unreadable config (#113620) instead of
    widening this home's claim scope to every existing profile (#147532)."""
    (kanban_home / "config.yaml").write_text(section, encoding="utf-8")
    with kbc.connect() as conn, caplog.at_level("WARNING", logger="hermes_cli.kanban_db"):
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        assert kbd.has_spawnable_ready(conn) is False
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]
    assert any("cannot be resolved" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("config, expected", [
    ("", "any"),
    ("kanban:\n  dispatch_profiles: [researcher, sage]\n", "researcher, sage"),
    ("kanban:\n  dispatch_profiles: []\n", "none (fail-closed"),
    ("kanban: [1, 2]\n", "none (fail-closed"),
    ("kanban:\n#  dispatch_profiles: [sage]\n", "any"),
], ids=["absent", "listed", "empty_list", "non_mapping_section", "empty_section"])
def test_diagnostics_reports_resolved_allowlist(kanban_home, capsys, config, expected):
    """`hermes kanban diagnostics` (text and --json) shows what this home may claim."""
    import argparse
    import json

    from hermes_cli import kanban as kanban_cli

    if config:
        (kanban_home / "config.yaml").write_text(config, encoding="utf-8")
    assert kanban_cli._cmd_diagnostics(argparse.Namespace(task=None, severity=None, json=False)) == 0
    text = capsys.readouterr().out
    assert f"kanban.dispatch_profiles: {expected}" in text
    assert kanban_cli._cmd_diagnostics(argparse.Namespace(task=None, severity=None, json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == [{"task_id": None, "dispatch_profiles": payload[-1]["dispatch_profiles"], "diagnostics": []}]
    assert payload[-1]["dispatch_profiles"].startswith(expected)


@pytest.mark.parametrize("body", ["kanban: [unterminated", "- kanban\n", None],
                         ids=["broken_yaml", "non_mapping_root", "unreadable"])
@pytest.mark.parametrize("user", ["kanban: {dispatch_profiles: [default]}\n", ""], ids=["user_list", "user_unset"])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "cached"])
def test_unusable_managed_config_never_widens_claims(
    kanban_home, all_assignees_spawnable, monkeypatch, body, user, warm,
):
    """The administrator's file cannot be read, so its allowlist is unknown: the user's own
    grant (or the unset default) must not take its place."""
    from hermes_cli.config_effective import load_user_config_effective

    (kanban_home / "config.yaml").write_text(user, encoding="utf-8")
    managed = kanban_home / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    if body is None:
        (managed / "config.yaml").mkdir()  # reading a directory fails on every platform
    else:
        (managed / "config.yaml").write_text(body, encoding="utf-8")
    if warm:
        load_user_config_effective()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        assert kbd.has_spawnable_ready(conn) is False
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.spawned == []
    assert res.skipped_nonspawnable == [tid]
    assert kbd.dispatch_profile_allowlist_summary().startswith("none (fail-closed")


@pytest.mark.platforms("posix")  # symlinks
@pytest.mark.parametrize("linked", ["file", "directory"])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "cached"])
def test_managed_link_without_its_target_is_not_an_absent_policy(
    kanban_home, all_assignees_spawnable, monkeypatch, linked, warm,
):
    """While the link is there but its target is not, the administrator's list is unknown and no card is
    claimed; the list applies again once the target is back. Without the link there is no managed policy."""
    (kanban_home / "config.yaml").write_text("kanban: {dispatch_profiles: [default]}\n", encoding="utf-8")
    store, away, managed = (kanban_home / name for name in ("store", "away", "managed"))
    store.mkdir()
    (store / "config.yaml").write_text("kanban: {dispatch_profiles: [sage]}\n", encoding="utf-8")
    if linked == "file":
        managed.mkdir()
        link = managed / "config.yaml"
        link.symlink_to(store / "config.yaml")
    else:
        link = managed
        link.symlink_to(store, target_is_directory=True)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    spawned = []

    def spawn(task, _workspace, board=None):
        spawned.append(task.id)
        return 4242

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")

        def assert_refused(summary):
            assert kbd.dispatch_profile_allowlist_summary().startswith(summary)
            assert kbd.has_spawnable_ready(conn) is False
            assert kbd.dispatch_once(conn, spawn_fn=spawn).skipped_nonspawnable == [tid]
            task = kb.get_task(conn, tid)
            assert (task.status, task.claim_lock, spawned) == ("ready", None, [])
            assert "claimed" not in [e.kind for e in kb.list_events(conn, tid)]

        if warm:
            assert_refused("sage")
        store.rename(away)
        assert_refused("none (fail-closed")
        away.rename(store)
        assert_refused("sage")

        link.unlink()
        assert kbd.dispatch_profile_allowlist_summary() == "default"
        kbd.dispatch_once(conn, spawn_fn=spawn)
        assert spawned == [tid]


@pytest.mark.parametrize("shape", [
    "file",
    pytest.param("link_to_file", marks=pytest.mark.platforms("posix")),
    pytest.param("file_as_parent", marks=pytest.mark.platforms("posix")),  # Windows reports a plain missing path
])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "cached"])
def test_managed_dir_that_is_not_a_directory_is_not_an_absent_policy(
    kanban_home, all_assignees_spawnable, monkeypatch, shape, warm,
):
    """Something other than a directory sits where the managed directory, or its parent, is configured: the
    administrator's list is unknown and no card is claimed. Nothing at the path is no managed policy."""
    (kanban_home / "config.yaml").write_text("kanban: {dispatch_profiles: [default]}\n", encoding="utf-8")
    good, plain, managed = (kanban_home / name for name in ("good", "plain", "managed"))
    scope = "nested" if shape == "file_as_parent" else "."
    (good / scope).mkdir(parents=True)
    (good / scope / "config.yaml").write_text("kanban: {dispatch_profiles: [sage]}\n", encoding="utf-8")
    plain.write_text("not a directory\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed / scope))
    spawned = []

    def spawn(task, _workspace, board=None):
        spawned.append(task.id)
        return 4242

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")

        def assert_refused(summary):
            assert kbd.dispatch_profile_allowlist_summary().startswith(summary)
            assert kbd.has_spawnable_ready(conn) is False
            assert kbd.dispatch_once(conn, spawn_fn=spawn).skipped_nonspawnable == [tid]
            task = kb.get_task(conn, tid)
            assert (task.status, task.claim_lock, spawned) == ("ready", None, [])
            assert "claimed" not in [e.kind for e in kb.list_events(conn, tid)]

        if warm:
            good.rename(managed)
            assert_refused("sage")
            managed.rename(good)
        if shape == "link_to_file":
            managed.symlink_to(plain)
        else:
            managed.write_text("not a directory\n", encoding="utf-8")
        assert_refused("none (fail-closed")
        managed.unlink()
        good.rename(managed)
        assert_refused("sage")

        managed.rename(good)
        assert kbd.dispatch_profile_allowlist_summary() == "default"
        kbd.dispatch_once(conn, spawn_fn=spawn)
        assert spawned == [tid]


@pytest.mark.parametrize("body, expected", [
    ("kanban: {dispatch_profiles: [sage]}\n", "sage"),
    ("model: {default: pinned}\n", "default"),
    ("", "default"),
    ("kanban:\n", "default"),
], ids=["pins_list", "other_keys_only", "empty_file", "bare_section"])
def test_readable_managed_config_keeps_its_effect(kanban_home, monkeypatch, body, expected):
    """A managed file that reads well pins the list, or leaves the user's alone when it names none."""
    (kanban_home / "config.yaml").write_text("kanban: {dispatch_profiles: [default]}\n", encoding="utf-8")
    managed = kanban_home / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert kbd.dispatch_profile_allowlist_summary() == expected
