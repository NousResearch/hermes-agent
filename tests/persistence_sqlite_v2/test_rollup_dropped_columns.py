"""Columns nothing read for their stored value are gone (spec 036, P2 rows E5 and E6): ``session_rollup.display_count``,
``preview``, ``cwd``, ``git_repo_root``, ``has_prompt``, ``model`` and ``billing_provider``, and
``projection_state.rebuild_holder``. The fold and the reconciliation neither read nor write them, and the fold's row
statements no longer join the newest root ``prefixes`` row; what users read (previews, totals with their live model and billing route)
still comes from the ledgers."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.projections import rollup, runner
from tests.persistence_sqlite_v2.test_rollup_runner import Ledger

ROLLUP_DROPPED = ("display_count", "preview", "cwd", "git_repo_root", "has_prompt", "model", "billing_provider")
FOLD_STATEMENTS = ("rollup.fold.row", "rollup.reconcile.row", "rollup.fold.upsert", "rollup.reconcile.upsert",
                   "rollup.reconcile.stored", "rollup.fold.first_user")


@pytest.fixture
def holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(runner.ENV_SWITCH, "0")
    h = StoreHolder(tmp_path / "state.db")
    try:
        yield h
    finally:
        h.close()


def _columns(path: Path, table: str) -> list[str]:
    with closing(sqlite3.connect(str(path))) as conn:
        return [c[1] for c in conn.execute(f"PRAGMA table_info({table})")]


def test_the_dropped_columns_are_not_declared(holder: StoreHolder, tmp_path: Path):
    rollup_cols = _columns(tmp_path / "projections.db", "session_rollup")
    assert set(rollup_cols).isdisjoint(ROLLUP_DROPPED)
    assert rollup_cols[-1] == "usage_through" and {"first_user_seq", "entry_count"} <= set(rollup_cols)
    assert "rebuild_holder" not in _columns(tmp_path / "projections.db", "projection_state")


def test_the_fold_and_reconcile_statements_name_none_of_them_and_read_no_prefix():
    for name in FOLD_STATEMENTS:
        sql = sql_registry.get(name).sql
        for column in ROLLUP_DROPPED:
            assert f"r.{column}" not in sql and f"session_rollup.{column}" not in sql, (name, column)
    for name in ("rollup.fold.upsert", "rollup.reconcile.upsert", "rollup.reconcile.stored"):
        sql = sql_registry.get(name).sql
        head = sql.split("VALUES")[0] if "VALUES" in sql else sql.split("FROM")[0]
        assert not any(f" {c}" in head or f"({c}" in head for c in ROLLUP_DROPPED), name
    for name in ("rollup.fold.row", "rollup.reconcile.row"):       # the route winner's own prefix probe stays
        assert "LEFT JOIN prefixes" not in sql_registry.get(name).sql, name
    assert "substr" not in sql_registry.get("rollup.fold.first_user").sql


def test_a_fold_and_a_reconcile_still_serve_the_preview_and_the_live_route(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1", body="first question")
    led.entry("s1", role="assistant", body="answer", tools=1)
    led.usage("s1", model="m", billing_provider="prov", input_tokens=10, output_tokens=2, estimated_cost_usd=0.5)
    assert rollup.fold_now(holder) == 1
    led.entry("s1", kind="rewind", role=None, body=None, cover=(2, 2))
    led.entry("s1", body="later")
    assert rollup.fold_now(holder) == 1
    assert rollup.reconcile_now(holder)["drift"] == 0
    with holder.read(snapshot=True) as conn:
        assert rollup.read_batch_previews(conn, ["s1"]) == {"s1": "first question"}
        totals = rollup.read_session_totals(conn, "s1")
        first_user_seq, = conn.execute("SELECT first_user_seq FROM pj.session_rollup WHERE session_id = 's1'").fetchone()
    assert (totals.message_count, totals.tool_call_count) == (2, 0)
    assert (totals.model, totals.billing_provider) == ("m", "prov") and first_user_seq == 1
