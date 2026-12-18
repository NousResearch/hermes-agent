"""``group_chat_rooms`` on the SQLite backend: the read never creates either hosted-room file, and a file that has the
room table without the event or link table raises the contract's ``PermanentStoreError`` (the reference backend
cannot hold such a file, so the contract suite cannot pin it)."""

from __future__ import annotations

import contextlib
import sqlite3

import pytest

from persistence import PermanentStoreError
from persistence.gateway.hosted_rooms import GroupChatRooms
from tests.persistence_sqlite.hosted._task_fixtures import Hosted, make_hosted, seed_room


@pytest.fixture
def hosted() -> Hosted:
    hosted = make_hosted()
    yield hosted
    hosted.backend.close()


def test_a_missing_shared_file_reads_no_rooms_and_is_not_created(hosted):
    path = hosted.path("shared")
    assert not path.exists()

    assert hosted.store.hosted_rooms.group_chat_rooms(placement="shared", since=0.0) == GroupChatRooms((), frozenset())
    assert not path.exists()


@pytest.mark.parametrize("placement", ["profile", "shared"])
@pytest.mark.parametrize("table", ["hosted_room_events", "hosted_room_links"])
def test_a_file_with_rooms_but_no_event_or_link_table_raises(hosted, placement, table):
    seed_room(hosted, placement)
    with contextlib.closing(sqlite3.connect(hosted.path(placement))) as conn, conn:
        conn.execute(f"DROP TABLE {table}")

    with pytest.raises(PermanentStoreError, match=table):
        hosted.store.hosted_rooms.group_chat_rooms(placement=placement, since=0.0)
