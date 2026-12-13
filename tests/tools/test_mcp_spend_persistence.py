"""ADR-003 F6 — spend tallies persist write-through and survive a restart.

``<hermes_home>/mcp-spend.db`` holds ``(policy_key, session_key, amount, updated_at)``; every booked
/ refunded charge writes through, a read of a tally the process has not seen resumes it from disk,
session rotation and the unscoped→scoped rekey move rows, and rows older than the retention window
are pruned on open. A sidecar that cannot be opened degrades to per-process tallies with one warning.
"""

import json
import sqlite3
import time

import pytest

from tools import mcp_tool_costs as costs


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    costs._reset_spend_cache()
    monkeypatch.setattr(costs, "_unscoped_moved_to", None)
    yield
    costs._reset_spend_cache()


POLICY = costs.CostPolicy({"search": costs.ToolCost(3, 3)}, limit=10, unit="credits")


def _charge(session: str = "chat-1", policy_key="srv") -> costs.Charge:
    return costs.Charge((policy_key, session), "srv", "search", POLICY.costs["search"], POLICY)


def _rows():
    conn = sqlite3.connect(costs.spend_db_path())
    try:
        return conn.execute("SELECT policy_key, session_key, amount FROM mcp_spend ORDER BY 1, 2").fetchall()
    finally:
        conn.close()


def test_db_lives_in_the_hermes_home(tmp_path):
    assert costs.spend_db_path() == str(tmp_path / "mcp-spend.db")


def test_a_booked_charge_is_written_through():
    _charge().book()
    assert _rows() == [(json.dumps("srv"), "chat-1", 3.0)]


def test_a_restart_resumes_the_prior_spend():
    charge = _charge()
    charge.book()
    charge.book()
    assert charge.spent() == 6.0

    costs._reset_spend_cache()  # a new process: empty dict, new connection
    revived = _charge()
    assert revived.spent() == 6.0


def test_the_limit_is_respected_across_a_restart():
    """3+3+3 against a 10-credit limit: the 4th call is over and must be refused after a restart."""
    for _ in range(3):
        _charge().book()
    costs._reset_spend_cache()
    booked, spent = _charge().reserve_within_limit()
    assert (booked, spent) == (False, 9.0)


def test_a_refund_is_written_through():
    charge = _charge()
    charge.book()
    charge.refund()
    assert _rows() == [(json.dumps("srv"), "chat-1", 0.0)]
    costs._reset_spend_cache()
    assert _charge().spent() == 0.0


def test_session_rotation_moves_the_persisted_rows():
    _charge("old-chat").book()
    costs.transfer_session("old-chat", "new-chat")
    assert _rows() == [(json.dumps("srv"), "new-chat", 3.0)]
    costs._reset_spend_cache()
    assert _charge("new-chat").spent() == 3.0
    assert _charge("old-chat").spent() == 0.0


def test_unscoped_rekey_moves_the_persisted_rows():
    _charge(policy_key="athena").book()
    costs.rekey_unscoped("profile-x")
    assert _rows() == [(json.dumps(["profile-x", "athena"]), "chat-1", 3.0)]
    costs._reset_spend_cache()
    assert _charge(policy_key=("profile-x", "athena")).spent() == 3.0
    # A charge built before the move resolves to the moved key, never a fresh budget.
    assert _charge(policy_key="athena").spent() == 3.0
    costs._unscoped_moved_to = None
    assert _charge(policy_key="athena").spent() == 0.0


def test_stale_rows_are_pruned_on_open():
    costs._spend_connection()
    conn = sqlite3.connect(costs.spend_db_path())
    conn.execute("INSERT INTO mcp_spend VALUES (?, ?, ?, ?)", (json.dumps("old"), "chat", 5.0,
                                                               time.time() - 400 * 86400))
    conn.commit()
    conn.close()
    costs._reset_spend_cache()
    assert _charge(policy_key="old").spent() == 0.0
    assert _rows() == []


def test_an_unavailable_sidecar_degrades_without_failing_the_call(caplog, tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    blocked.write_text("")  # a FILE where the DB directory should be: connect() cannot proceed
    monkeypatch.setenv("HERMES_HOME", str(blocked / "home"))
    costs._reset_spend_cache()
    import logging
    with caplog.at_level(logging.WARNING, logger="tools.mcp_tool"):
        charge = _charge()
        charge.book()
        assert charge.spent() == 3.0  # per-process tally still enforces the budget
    assert [r for r in caplog.records if "cannot be persisted" in r.getMessage()]


def test_a_new_policy_key_does_not_read_another_servers_tally():
    _charge(policy_key="srv-a").book()
    costs._reset_spend_cache()
    assert _charge(policy_key="srv-b").spent() == 0.0
    assert _charge(policy_key="srv-a").spent() == 3.0
