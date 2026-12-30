"""The forward migration refuses a legacy store holding a body with a member a typed column reads more than once
(guide R5 b, R6): the decode keeps the last, SQLite's path reads keep the first, and which one is meant is not guessed.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing

import pytest

from persistence.sqlite_v2.ddl.state import RECEIPT_PATHS, TURN_PATHS, duplicated_member
from persistence.sqlite_v2.migrate import _ledgers as lg
from persistence.sqlite_v2.migrate.errors import MigrationRefused

from .conftest import legacy_home, stage


@pytest.mark.parametrize("text, paths, member", [
    ('{"native_text_v1": {"source": {"platform": "a", "platform": "b"}}}', TURN_PATHS, "native_text_v1.source.platform"),
    ('{"native_text_v1": {}, "native_text_v1": {}}', TURN_PATHS, "native_text_v1"),
    ('{"api_turn_v1": {"media": 1, "media": 2}}', TURN_PATHS, "api_turn_v1.media"),
    ('{"attachments_v1": {"media": [], "media": []}}', TURN_PATHS, "attachments_v1.media"),
    ('{"text": "a", "text": "b", "native_text_v1": {"other": 1, "other": 2}}', TURN_PATHS, None),
    ('{"session_id": "a", "session_id": "a"}', RECEIPT_PATHS, "session_id"),
    ('{"entry": {"session_id": "a", "session_id": "b"}}', RECEIPT_PATHS, "entry.session_id"),
    ('{"entry": {"route": 1, "route": 2}, "lineage": ["a", "a"]}', RECEIPT_PATHS, None),
    ('{"revision": 1, "revision": 1}', RECEIPT_PATHS, "revision"),
    ('[{"session_id": 1, "session_id": 2}]', RECEIPT_PATHS, None),
    ("not json", RECEIPT_PATHS, None),
])
def test_the_duplicated_member_is_named_only_on_a_typed_path(text, paths, member):
    assert duplicated_member(text, paths) == member


def test_the_duplicate_check_is_one_pass_over_an_object_of_many_keys():
    """Review F7: an object of 60,000 distinct keys (the quadratic check took 0.27 s at 4,800) is checked in one pass,
    and a repeat among them is still found."""
    many = {f"k{i}": i for i in range(60_000)}
    text = json.dumps({"native_text_v1": {"source": many}, **many})
    started = time.perf_counter()
    assert duplicated_member(text, TURN_PATHS) is None
    assert time.perf_counter() - started < 3.0
    assert duplicated_member(text[:-1] + ', "native_text_v1": {}}', TURN_PATHS) == "native_text_v1"


def _plant(home, sql: str, args: tuple) -> None:
    with closing(sqlite3.connect(home / "state.db")) as conn:
        assert conn.execute(sql, args).rowcount == 1
        conn.commit()


def test_a_turn_payload_with_a_duplicated_typed_member_is_refused(tmp_path):
    home = legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        admission, payload = conn.execute("SELECT admission_id, payload_json FROM session_admissions LIMIT 1").fetchone()
    body = json.loads(payload)
    assert isinstance(body, dict)
    planted = json.dumps(body)[:-1] + (", " if body else "") + '"native_text_v1": {}, "native_text_v1": {"x": 1}}'
    _plant(home, "UPDATE session_admissions SET payload_json = ? WHERE admission_id = ?", (planted, admission))
    with pytest.raises(MigrationRefused, match=r"^unsupported: .*'native_text_v1' more than once") as refused:
        stage(home)
    assert admission in refused.value.detail and "run migrate-store again" in refused.value.detail


def test_a_receipt_with_a_duplicated_typed_member_is_refused(tmp_path):
    home = legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        key, value = conn.execute("SELECT key, value FROM state_meta WHERE substr(key, 1, ?) = ? LIMIT 1",
                                  (len(lg.LOCAL_POLICY_PREFIX), lg.LOCAL_POLICY_PREFIX)).fetchone()
    body = json.loads(value)
    assert lg.local_receipt(value) is not None and isinstance(body.get("session_id"), str)
    planted = '{"session_id": 7, ' + value.lstrip()[1:]
    assert lg.local_receipt(planted) is not None
    _plant(home, "UPDATE state_meta SET value = ? WHERE key = ?", (planted, key))
    with pytest.raises(MigrationRefused, match=r"^unsupported: the receipt 'create:.*'session_id' more than once"):
        stage(home)


def test_a_creation_receipt_whose_lineage_is_text_then_an_array_is_refused(tmp_path):
    """The body shape test_statements_compiled_once's reset-chain case planted (a text lineage, then an array lineage): the
    migration refuses it by key, so no migrated store holds it."""
    home = legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        key, value = conn.execute("SELECT key, value FROM state_meta WHERE substr(key, 1, ?) = ? LIMIT 1",
                                  (len(lg.LOCAL_POLICY_PREFIX), lg.LOCAL_POLICY_PREFIX)).fetchone()
    owner = key[len(lg.LOCAL_POLICY_PREFIX):]
    planted = '{"lineage": "x", "lineage": ["' + owner + '", "b"], ' + value.lstrip()[1:]
    assert lg.local_receipt(planted) is not None
    _plant(home, "UPDATE state_meta SET value = ? WHERE key = ?", (planted, key))
    with pytest.raises(MigrationRefused, match=rf"^unsupported: the receipt 'create:{owner}' .*'lineage' more than once"):
        stage(home)
