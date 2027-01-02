"""CJK search routing for Kanban-source rows, which leave the compact trigram index.

A three-or-more-character CJK query normally routes to the trigram index, and the Kanban
source is excluded from that index. An explicit ``source_filter=['kanban']`` must
therefore still find worker content through the LIKE fallback, while the unfiltered
trigram search keeps the interactive matches it served before.
"""

from __future__ import annotations

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def db(tmp_path):
    session_db = StoreHolder(db_path=tmp_path / "state.db")
    if not session_db._trigram_available:
        session_db.close()
        pytest.skip("trigram tokenizer unavailable in this SQLite build")
    yield session_db
    session_db.close()


def test_explicit_kanban_filter_finds_cjk_through_like_while_unfiltered_keeps_interactive(db: StoreHolder):
    create_session(db, "cli", source="cli")
    create_session(db, "kanban", source="kanban")
    cli_id = append_message(db, "cli", role="assistant", content="交付汇报 大别山项目 已归档")
    kanban_id = append_message(db, "kanban", role="assistant", content="worker 大别山项目 交付完成")

    assert [row["id"] for row in search_messages(db, "大别山项目", source_filter=["kanban"])] == [kanban_id]
    assert [row["id"] for row in search_messages(db, "大别山项目")] == [cli_id]
    # The word index still serves the Kanban transcript for non-CJK queries.
    assert [row["id"] for row in search_messages(db, "worker")] == [kanban_id]


def test_unfiltered_cjk_retry_does_not_return_kanban_rows(db: StoreHolder):
    create_session(db, "kanban", source="kanban")
    kanban_id = append_message(db, "kanban", role="assistant", content="worker 大别山项目 交付完成")

    # The trigram miss retry scans LIKE, but only rows the trigram index covers.
    assert search_messages(db, "大别山项目") == []
    assert [row["id"] for row in search_messages(db, "大别山项目", source_filter=["kanban"])] == [kanban_id]
