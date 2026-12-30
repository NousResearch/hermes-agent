"""Four indexes no plan, foreign-key program, trigger program or INDEXED BY names are gone (spec 036, P2 row E4):
``deliveries_open``, ``deliveries_platform``, ``session_views_project`` and ``usage_at``. The foreign-key index
``messages_prefix_sha`` and every ``subscriptions`` index stay."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from persistence.sqlite_v2._holder import StoreHolder

DROPPED = ("deliveries_open", "deliveries_platform", "session_views_project", "usage_at")
KEPT = ("messages_prefix_sha", "subscriptions_live_chat", "subscriptions_live_client", "subscriptions_one_active",
        "subscriptions_session", "subscriptions_session_all", "deliveries_address", "deliveries_subscription",
        "usage_session", "usage_turn")


def test_the_four_unused_indexes_are_not_declared_and_the_kept_ones_are(tmp_path: Path):
    StoreHolder(tmp_path / "state.db").close()
    with closing(sqlite3.connect(str(tmp_path / "state.db"))) as conn:
        indexes = {name for name, in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'index'")}
    assert indexes.isdisjoint(DROPPED), sorted(indexes & set(DROPPED))
    assert set(KEPT) <= indexes, sorted(set(KEPT) - indexes)
