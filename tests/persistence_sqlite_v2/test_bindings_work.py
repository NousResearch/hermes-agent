"""Bindings: each test pins the work a ledger line removed, red at the base
(``3f0a7265d0c3``), and beside it that the verb answers as before.

- L13 WA-N2: a create-receipt write cuts the lineage member's text without walking the whole receipt text again.
- L67 WA-F4: the lineage projection is read once per verb and reused by the adoption walk and the validation.
- L71 WA-N4: the hand-off of moved receipts filters by lanes in SQL and reads the typed lineage, never a receipt body.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import ProfileScope, SessionId
from persistence.authority.bindings import local_session_id
from persistence.conversation.sessions import NewSession
from persistence.core.canonical import canonical_json
from persistence.sqlite_v2 import _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.authority import _bindings_lineage
from persistence.sqlite_v2.ddl import state as ddl_state
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text
from tests.persistence_sqlite_v2.test_bindings_v2 import _compress, _reset, begin, counted, local_binding, raw, reserve

TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)
MARKER = "pp-g-policy-marker-" + "p" * 4000


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "profile"
    home.mkdir()
    backend = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield backend.open(ProfileScope(profile_dir=home, name="default"))
    finally:
        backend.close()


def _sql(name: str) -> str:
    return sql_registry.get(name).sql


def _stored(store: Any, owner: str) -> tuple:
    return raw(store, f"SELECT result_json, {TYPED} FROM receipts WHERE key = ?", (f"create:{owner}",))[0]


# ------------------------------------------------------------------ L13 WA-N2

def test_receipt_writes_cut_the_lineage_without_walking_the_receipt(store, monkeypatch):
    real = ddl_state._members_text
    walked: list[str] = []

    def spy(text: str) -> dict:
        walked.append(text)
        return real(text)
    monkeypatch.setattr(ddl_state, "_members_text", spy)
    epoch = begin(store)
    owner = local_session_id("default", "user-1", "req-1")
    binding = local_binding(policy={"config_json": MARKER}, lineage=(SessionId(owner),))
    store.bindings.reserve(epoch=epoch, binding=binding, owner=None)          # bindings.reserve
    child = 'seg-\u00e9\u2603"q\\'
    _reset(store, epoch, owner, child)                                        # advance_local_target's commit
    assert len(walked) == 2                                                   # both writes carry a lineage
    assert not any(MARKER in text for text in walked), "a lineage cut walked the receipt's policy"
    stored, *typed = _stored(store, owner)
    assert tuple(typed) == receipt_typed_text(stored)                         # the cells the whole-text cut gave
    assert json.loads(typed[RECEIPT_TYPED.index("r_lineage")]) == [owner, child]
    assert raw(store, "SELECT r_lineage = json_extract(result_json, '$.lineage') FROM receipts WHERE key = ?",
               (f"create:{owner}",)) == [(1,)]
    assert store.bindings.receipt(SessionId(owner)).lineage == (owner, child)


@pytest.mark.parametrize("receipt", [
    {"session_id": "s", "route": "r", "entry": {"session_id": "s"}, "policy": {"x": MARKER}},
    {"session_id": "s", "route": "r", "entry": {"session_id": "t"}, "policy": {"x": 1.5},
     "lineage": ["s", "t\u00e9\u2603\"\\\u2028", "\ud83d\ude00"]},
    {"session_id": "s", "lineage": "not-a-list", "route": ["a", {"b": 1e300, "a": [True, None, -0.0]}],
     "operation": {"z": 1, "a": "\u00e9"}, "status": [1, 2.25, "x"], "revision": {"n": 9223372036854775807},
     "branched_session_id": ["b"], "entry": {"session_id": ["odd"]}, "policy": {"k": [MARKER]}},
    {"session_id": 5, "lineage": [], "route": {}, "entry": {}, "policy": {}},
])
def test_receipt_cells_equal_the_whole_text_cut(receipt):
    from persistence.sqlite_v2.authority._bindings_store import receipt_cells
    assert receipt_cells(receipt) == receipt_typed(receipt, canonical_json(receipt))
    assert receipt_cells(receipt) == receipt_typed_text(canonical_json(receipt))


# ------------------------------------------------------------------ L67 WA-F4

def _counts(seen: list[str], *names: str) -> tuple[int, ...]:
    return tuple(sum(1 for sql in seen if sql == _sql(name)) for name in names)


def _chain(store: Any) -> tuple[Any, Any, str]:
    epoch = begin(store)
    binding, reserved = reserve(store, epoch)
    owner = str(binding.session_id)
    _compress(store, owner, "c1", route=binding.route, owner=owner, user="user-1")
    _compress(store, "c1", "c2", route=binding.route, owner=owner, user="user-1")
    return epoch, reserved, owner


def test_restorable_reads_each_node_once_on_a_compression_chain(store):
    _epoch, reserved, owner = _chain(store)
    with counted() as seen:
        restored = store.bindings.restorable(reserved.binding)
    assert (restored.current_target, restored.lineage) == ("c2", (owner, "c1", "c2"))
    # one node read (the lineage), the children of each compression-ended node once, no end-reason probe
    assert _counts(seen, "sessions.nodes", "sessions.children", "bindings.node_end_reason") == (1, 2, 0), seen


def test_compression_adoptable_reads_no_step_node_twice(store):
    _epoch, reserved, _owner = _chain(store)
    with counted() as seen:
        assert store.bindings.compression_adoptable(reserved.binding) is True
    assert _counts(seen, "sessions.nodes", "sessions.children", "bindings.node_end_reason") == (1, 2, 1), seen


def test_adopting_validates_on_the_nodes_the_walk_read(store):
    epoch, reserved, owner = _chain(store)
    with counted() as seen:
        store.bindings.adopt_untracked_compression(epoch=epoch, session_id=reserved.binding.session_id,
                                                   expected=reserved.binding)
    assert _counts(seen, "sessions.nodes.writer", "sessions.children.writer") == (1, 2), seen
    adopted = store.bindings.receipt(reserved.binding.session_id)
    assert (adopted.current_target, adopted.lineage) == ("c2", (owner, "c1", "c2"))
    assert store.bindings.validate_lineage(adopted) == "c2"


def test_restorable_on_a_tip_not_ended_by_compression_reads_the_lineage_once(store):
    # O21's path: the tip's end reason comes from the lineage read, not a second probe of the same row.
    _binding, reserved = reserve(store, begin(store))
    with counted() as seen:
        assert store.bindings.restorable(reserved.binding) == reserved.binding
    assert seen == [_sql("sessions.nodes")], seen


def test_a_child_read_with_its_parent_is_the_node_read_by_id(store):
    from persistence.sqlite_v2.conversation._session_graph import children_of, nodes
    _epoch, _reserved, owner = _chain(store)
    store.sessions.create(NewSession(SessionId("fork"), "tool", parent_session_id=SessionId(owner)))
    raw(store, "UPDATE sessions SET title = 'T' WHERE id = 'c1'")
    with store.holder().read() as conn:
        for parent in (owner, "c1"):
            node = nodes(conn, [parent])[parent]
            kids = children_of(conn, node)
            assert kids
            by_id = nodes(conn, [kid.id for kid in kids])
            assert [kid.cells for kid in kids] == [by_id[kid.id].cells for kid in kids]


def test_answers_hold_on_cycles_forks_and_resets(store):
    epoch = begin(store)
    binding, _reserved = reserve(store, epoch)
    owner = str(binding.session_id)
    _reset(store, epoch, owner, "r1")
    moved = store.bindings.receipt(binding.session_id)
    _compress(store, "r1", "r1-c", route=binding.route, owner=owner, user="user-1")
    store.sessions.create(NewSession(SessionId("r1-tool"), "tool", parent_session_id=SessionId("r1")))
    restored = store.bindings.restorable(moved)
    assert (restored.current_target, restored.lineage) == ("r1-c", (owner, "r1", "r1-c"))
    assert store.bindings.compression_adoptable(moved) is True
    store.bindings.adopt_untracked_compression(epoch=epoch, session_id=binding.session_id, expected=moved)
    adopted = store.bindings.receipt(binding.session_id)
    assert adopted.lineage == (owner, "r1", "r1-c")
    assert store.bindings.compression_adoptable(adopted) is False
    assert store.bindings.restorable(adopted) == adopted


@pytest.mark.parametrize("member", [{}, ["x"], 5])
def test_a_lineage_member_that_is_no_text_is_still_refused(store, member):
    # Review R1 F1: restorable reads the lineage's nodes before the validation, which must still refuse the member.
    from persistence import AuthorityRefusal
    _binding, reserved = reserve(store, begin(store), lineage=(member,))
    for call in (store.bindings.restorable, store.bindings.validate_lineage):
        with pytest.raises(AuthorityRefusal) as caught:
            call(reserved.binding)
        assert caught.value.reason == "storage_unavailable"
    assert store.bindings.compression_adoptable(reserved.binding) is False


# ------------------------------------------------------------------ L71 WA-N4

class _Rows:
    def __init__(self, rows: list) -> None:
        self._rows = rows

    def fetchall(self) -> list:
        return list(self._rows)

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _Recording:
    """A connection that keeps every row a statement handed to Python."""

    def __init__(self, conn: Any, fetched: list[tuple[str, tuple]]) -> None:
        self._conn, self._fetched = conn, fetched

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def execute(self, sql: str, *params: Any) -> Any:
        cursor = self._conn.execute(sql, *params)
        if not sql.lstrip().upper().startswith(("SELECT", "WITH")):
            return cursor
        rows = cursor.fetchall()
        self._fetched.extend((sql, tuple(row)) for row in rows)
        return _Rows(rows)


def _moved_to(store: Any, sid: str, lane: str, key: str) -> None:
    raw(store, "UPDATE session_origins SET session_key = ?, source = ?, chat_id = '9' WHERE session_id = ?",
        (key, lane, sid))


def test_hand_off_filters_lanes_in_sql_and_reads_no_receipt_body(store, monkeypatch):
    epoch = begin(store)
    first, _ = reserve(store, epoch, policy={"config_json": MARKER})
    owner = str(first.session_id)
    _reset(store, epoch, owner, "seg-2")
    _moved_to(store, "seg-2", "telegram", "agent:main:telegram:dm:9")
    other, _ = reserve(store, epoch, request="r-slack", policy={"config_json": MARKER})
    _moved_to(store, str(other.session_id), "slack", "agent:main:slack:dm:9")
    plain, _ = reserve(store, epoch, request="r-plain", policy={"config_json": MARKER})
    _moved_to(store, str(plain.session_id), "telegram", "agent:main:telegram:dm:8")
    monkeypatch.setattr(_bindings_lineage, "decode", lambda _raw: pytest.fail("a moved receipt body was decoded"))
    fetched: list[tuple[str, tuple]] = []
    handed = store.holder().write(
        lambda conn: _bindings_lineage.hand_off_moved(_Recording(conn, fetched), frozenset({"telegram"})))
    assert handed == {owner: ("seg-2", "telegram"), str(plain.session_id): (str(plain.session_id), "telegram")}
    assert not any(MARKER in str(cell) for _sql_text, row in fetched for cell in row)
    moved = [row for sql, row in fetched if sql == _sql("bindings.moved_receipts")]
    assert sorted(row[0] for row in moved) == sorted(handed)                  # the slack receipt never left SQL
    assert store.bindings.receipt(other.session_id).session_id == other.session_id


def test_hand_off_keeps_what_it_kept_and_hands_what_it_handed(store):
    epoch = begin(store)
    cases = {"no-list": "stays", "bad-member": "stays", "null-body": "stays", "null-lineage": "stays",
             "no-lineage": "handed", "untyped-array": "handed", "array": "handed"}
    owners: dict[str, str] = {}
    for name in cases:
        binding, _ = reserve(store, epoch, request=f"r-{name}")
        owner = owners[name] = str(binding.session_id)
        text = _stored(store, owner)[0]
        receipt = json.loads(text)
        typed = None
        if name == "no-list":
            receipt["lineage"] = "seg"
        elif name == "bad-member":
            receipt["lineage"] = [owner, 5]
        elif name == "null-lineage":
            receipt["lineage"] = None
        elif name == "array":
            receipt["lineage"] = [owner, f"{owner}-x"]
        elif name == "untyped-array":
            receipt["lineage"] = [owner, f"{owner}-y"]
            body = json.dumps(receipt)
            typed = tuple(None if c == "r_lineage" else v for c, v in zip(RECEIPT_TYPED, receipt_typed_text(body)))
        body = json.dumps(receipt)
        raw(store, f"UPDATE receipts SET result_json = ?, {TYPED_SET} WHERE key = ?",
            (None if name == "null-body" else body, *(typed or receipt_typed_text(body)), f"create:{owner}"))
        _moved_to(store, owner, "telegram", f"agent:main:telegram:dm:{name}")
    handed = store.bindings.release_handed_off_receipts(epoch=epoch, lanes=frozenset({"telegram"}))
    assert sorted(handed) == sorted(owners[name] for name, fate in cases.items() if fate == "handed")
    assert all(target == owner and source == "telegram" for owner, (target, source) in handed.items())
    assert store.bindings.release_handed_off_receipts(epoch=epoch, lanes=frozenset({"slack", 7})) == {}
