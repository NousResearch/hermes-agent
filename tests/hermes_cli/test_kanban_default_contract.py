"""Regression tests for #167149 — ``kanban.default_completion_contract``.

An omitted contract used to mean ``local-only`` unconditionally, so a board whose
cards all target one repository could silently skip its own PR gate by forgetting
``--completion-contract`` on a single card. The default applies only when the
caller omitted the argument: an explicit value (including an explicit
``local-only``) always wins, and a bad *configured* value is ignored rather than
making every card un-creatable.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli.kanban_db_default_contract import (
    configured_default,
    resolve_completion_contract,
)


@pytest.fixture()
def configured(monkeypatch):
    """Set ``kanban.default_completion_contract`` as the loader would see it.

    Wraps the real loader rather than replacing it, so unrelated config reads
    during ``create_task`` keep working.
    """
    import hermes_cli.config as config_mod

    real = config_mod.load_config_readonly

    def _set(value):
        def _load():
            cfg = dict(real())
            cfg["kanban"] = {**cfg.get("kanban", {}),
                             "default_completion_contract": value}
            return cfg

        monkeypatch.setattr(config_mod, "load_config_readonly", _load)
        return value

    return _set


def test_omitted_contract_inherits_the_configured_default(configured):
    configured("acme/repo")
    assert resolve_completion_contract(None) == "acme/repo"


def test_pr_url_default_is_accepted(configured):
    configured("https://github.com/acme/repo/pull/7")
    assert resolve_completion_contract(None) == "https://github.com/acme/repo/pull/7"


def test_explicit_contract_wins_over_the_default(configured):
    configured("acme/repo")
    assert resolve_completion_contract("other/repo") == "other/repo"


def test_explicit_local_only_wins_over_the_default(configured):
    """``local-only`` is a choice, not an omission: never re-upgraded."""
    configured("acme/repo")
    assert resolve_completion_contract("local-only") == "local-only"


def test_absent_and_blank_defaults_keep_local_only(configured):
    configured("")
    assert configured_default() is None
    assert resolve_completion_contract(None) == "local-only"


def test_invalid_configured_default_is_ignored(configured):
    """One bad config line must not make every card un-creatable."""
    configured("not a contract")
    assert resolve_completion_contract(None) == "local-only"


def test_invalid_caller_contract_still_raises(configured):
    """A bad value the caller passed stays the caller's error to see."""
    configured("acme/repo")
    with pytest.raises(ValueError):
        resolve_completion_contract("not a contract")


def test_unreadable_config_keeps_local_only(monkeypatch):
    import hermes_cli.config as config_mod

    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    assert resolve_completion_contract(None) == "local-only"


@pytest.fixture()
def isolated_kanban_home(tmp_path, monkeypatch):
    """Fresh HERMES_HOME with a clean kanban DB."""
    test_home = tmp_path / ".hermes"
    test_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(test_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db

    return kanban_db


def _created_contract(kb, **kwargs) -> str:
    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        task_id = kb.create_task(conn, title="t1", **kwargs)
        row = conn.execute(
            "SELECT completion_contract FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
    return row["completion_contract"]


def test_create_task_without_a_contract_uses_the_default(isolated_kanban_home, configured):
    configured("acme/repo")
    assert _created_contract(isolated_kanban_home) == "acme/repo"


def test_create_task_explicit_contract_beats_the_default(isolated_kanban_home, configured):
    configured("acme/repo")
    assert _created_contract(isolated_kanban_home, completion_contract="local-only") == "local-only"


def test_create_task_without_a_default_is_unchanged(isolated_kanban_home, configured):
    """No default configured: create_task's existing local-only fallback holds."""
    configured("")
    assert _created_contract(isolated_kanban_home) == "local-only"


def test_a_repository_with_no_required_checks_says_so_in_its_receipt(monkeypatch):
    """The gate's own remedy is machine-readable, not a sentence to parse.

    A board that forgot to configure required checks should be able to see that
    from the receipt, so the fixable cause is not confused with a collection
    failure the caller has to diagnose.
    """
    import hermes_cli.kanban_pr_acceptance as kpa

    def fake_api(endpoint, **kwargs):
        if endpoint == "graphql":
            return {"data": {"repository": {"pullRequest": {
                "headRefOid": "a" * 40,
                "baseRefName": "main",
                "state": "OPEN",
                "baseRef": {"branchProtectionRule": {"requiredStatusChecks": []}},
            }}}}
        return [[]]  # paginated rules pages: no required_status_checks rule

    monkeypatch.setattr(kpa, "_api", fake_api)
    receipt = kpa.collect_acceptance("acme/repo", "https://github.com/acme/repo/pull/7")

    assert receipt["ok"] is False
    assert receipt["required"] == []
    assert receipt["suggestion"] == "local-only"
    assert receipt["detail"].startswith("No repository-required checks")
