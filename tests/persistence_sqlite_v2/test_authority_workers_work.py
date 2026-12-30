"""Regressions for the sqlite-v2 workers and authority family: each test pins the redundant work a finding named as gone (a statement, a decode, a transaction, a header read)
and, beside it, that the verb still answers what it answered before.
"""

from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import ProfileScope, SessionId
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import _ddl, _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.authority import _admissions_rows, _admissions_writes, bindings as bindings_module
from persistence.sqlite_v2.migrate import _engine, _preflight
from tests.persistence_sqlite_v2.test_admissions_v2 import P, admit, counted, epoch, session
from tests.persistence_sqlite_v2.test_bindings_v2 import _compress, begin, raw, reserve, set_receipt
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text

# The typed receipt columns a raw-SQL seed fills from its body (P2 A2).
TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SLOTS = ", ".join("?" * len(RECEIPT_TYPED))
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "profile"
    home.mkdir()
    backend = SQLiteV2Backend({str(home): home / "state.db"})
    try:
        yield backend.open(ProfileScope(profile_dir=home, name="default"))
    finally:
        backend.close()


@pytest.fixture
def snapshots(store: Any, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """The ``snapshot`` flag of every read the store's holder lends."""
    holder = store.holder()
    taken: list[bool] = []
    original = holder.read

    def read(**kwargs: Any) -> Any:
        taken.append(bool(kwargs.get("snapshot", False)))
        return original(**kwargs)
    monkeypatch.setattr(holder, "read", read)
    return taken


def _sql(name: str) -> str:
    return sql_registry.get(name).sql


# ------------------------------------------------------------------ WA-F8: snapshots only where statements must agree

def test_one_statement_reads_open_no_snapshot_transaction(store, snapshots):
    ep = epoch(store)
    session(store, "s1")
    admit(store.admissions, ep, "r1")
    _binding, reserved = reserve(store, begin(store))
    sid = reserved.binding.session_id
    snapshots.clear()
    adm, bnd, rt = store.admissions, store.bindings, store.runtime
    for call in (lambda: adm.list(session_id="s1"), lambda: adm.list(session_id="s1", pending_only=False),
                 lambda: adm.has_pending(session_ids=["s1"]), lambda: adm.ledger_busy("s1", "s1"),
                 lambda: adm.list_unknown(), lambda: adm.latest_admission(session_id="s1", payload_marker="text"),
                 lambda: adm.pending_targets(statuses=frozenset({"queued"})), lambda: adm.settled_media(),
                 lambda: bnd.receipt(sid), lambda: bnd.local_session_ids(), lambda: bnd.list_lineages(),
                 lambda: bnd.boot_session_ids(), lambda: bnd.history_bindings([sid]), lambda: bnd.history_binding(sid),
                 lambda: rt.current_epoch(), lambda: rt.viewer_closes(), lambda: rt.viewer_close("s1"),
                 lambda: rt.retired_session("s1"), lambda: rt.deferred_pick("s1")):
        call()
    assert snapshots and not any(snapshots), snapshots


def test_multi_statement_reads_keep_their_snapshot(store, snapshots):
    ep = epoch(store)
    session(store, "s1")
    record = admit(store.admissions, ep, "r1")
    _binding, reserved = reserve(store, begin(store))
    sid = reserved.binding.session_id
    snapshots.clear()
    store.admissions.get(admission_id=record.admission_id)                   # live row, then tombstone
    store.admissions.settled_result(admission_id=record.admission_id)
    store.admissions.pending_targets(statuses=frozenset({"queued", "terminal"}))
    store.bindings.binding_marks(sid, lineage_of=sid)
    store.bindings.restorable(reserved.binding)
    store.runtime.policy_picks(str(sid))
    assert snapshots == [True] * 6                       # pp-f L69 WA-N1: find is one statement, no snapshot


# ------------------------------------------------------------------ WA-F10: settle decodes the payload once

def test_settle_decodes_the_payload_once_and_returns_the_settled_record(store, monkeypatch):
    ep = epoch(store)
    session(store, "s1")
    adm = store.admissions
    admit(adm, ep, "r1", payload={"text": "hello", "n": [1, 2.5, None]})
    claimed = adm.claim(epoch=ep, session_id="s1")
    decoded: list[Any] = []
    original = _admissions_rows.TurnRow.of.__func__

    def of(cls: Any, values: Any) -> Any:
        decoded.append(values)
        return original(cls, values)
    monkeypatch.setattr(_admissions_rows.TurnRow, "of", classmethod(of))
    with counted() as seen:
        settled = adm.settle(epoch=ep, admission_id=claimed.admission_id, generation=claimed.generation,
                             outcome="completed", result={"final_response": "ok"})
    assert len(decoded) == 1
    terminal = [sql for sql in seen if sql == _sql("admissions.settle.terminal")]
    assert len(terminal) == 1 and "payload_json" not in terminal[0].split("RETURNING", 1)[1]
    assert settled == adm.get(admission_id=claimed.admission_id)
    assert (settled.status, settled.outcome, settled.payload) == ("terminal", "completed",
                                                                  {"text": "hello", "n": [1, 2.5, None]})
    assert adm.settled_result(admission_id=claimed.admission_id).result == {"final_response": "ok"}


# ------------------------------------------------------------------ WA-F11: admit encodes the payload once

_PAYLOADS = [
    {"text": "plain"},
    {"text": "héllo ✓ 😀", "nested": {"b": [1, 2.5, True, None, {"z": "\u2028"}], "a": (1, "x")}},
    {"text": "stamped", "surface_v1": {"client": {"app": "desktop", "v": "1.2"}, "kind": "cli"}},
    {"text": "stamp only", "surface_v1": {"client": "x"}},
    {"text": 'quote " and \\ backslash', "big": 2 ** 70, "neg": -0.0, "f": 1e-7},
    {2: "int keys", 10: "decode to strings that sort differently"},
    {"text": "split pair \ud83d\ude00 and a lone \ud800"},
]


@pytest.mark.parametrize("payload", _PAYLOADS, ids=range(len(_PAYLOADS)))
@pytest.mark.parametrize("intent", ["queue", "steer"])
def test_the_admission_digest_matches_the_decoding_digest(payload, intent):
    stored, canonical = _admissions_rows.encoded_payload(payload)
    assert stored == _admissions_rows.payload_text(payload)
    for target in ("s1", "sé-\u00e9", "lone-\udc00"):
        assert (_admissions_rows.admission_digest(target, payload, stored, canonical, intent)
                == _admissions_rows.digest_of(target, stored, intent))


def test_admit_fingerprints_without_decoding_the_stored_payload(store, monkeypatch):
    ep = epoch(store)
    session(store, "s1")
    decodes: list[str] = []
    original = _admissions_rows.digest_of

    def digest_of(session_id: str, stored: str, intent: str) -> str:
        decodes.append(stored)
        return original(session_id, stored, intent)
    monkeypatch.setattr(_admissions_rows, "digest_of", digest_of)
    monkeypatch.setattr(_admissions_writes, "digest_of", digest_of)
    admit(store.admissions, ep, "r2", payload={"text": "y", "nested": {"k": ["v", 1.5]}})
    assert decodes == []
    # A surface stamp is dropped from the digest without decoding the stored text (pp-f L64 WA-F11): an exact retry
    # with another client stamp is the same admission.
    first = admit(store.admissions, ep, "r1", payload={"text": "x", "surface_v1": {"client": "a", "kind": "k"}})
    again, created = store.admissions.admit(epoch=ep, principal_id=P, session_id="s1", request_id="r1",
                                            payload={"text": "x", "surface_v1": {"client": "b", "kind": "k"}})
    assert (again.admission_id, created) == (first.admission_id, False)
    admit(store.admissions, ep, "r3", payload={"text": "\ud800"})          # a surrogate: the ASCII-escaped form
    assert len(decodes) == 1                                               # pp-f L64 WA-F11: the surrogate only


def test_the_admission_digest_is_the_stored_texts_whatever_the_caller_object_holds():
    # Astra R1 F3: the caller's mapping changing after it was encoded never changes the digest of what was stored.
    for original, changed in (({"text": "x", "surface_v1": {"client": "a"}}, {"text": "other", "surface_v1": {}}),
                              ({"text": "x", "surface_v1": {"client": "a"}}, {"text": "x"}),
                              ({"text": "x"}, {"text": "x", "surface_v1": {"client": "a"}})):
        stored, canonical = _admissions_rows.encoded_payload(original)
        assert (_admissions_rows.admission_digest("s1", changed, stored, canonical, "queue")
                == _admissions_rows.digest_of("s1", stored, "queue"))


# ------------------------------------------------------------------ WA-F12: a settled result is one row read

def test_a_terminal_result_poll_reads_its_row_once(store):
    ep = epoch(store)
    session(store, "s1")
    adm = store.admissions
    admit(adm, ep, "r1", payload={"text": "p" * 3000})
    claimed = adm.claim(epoch=ep, session_id="s1")
    adm.settle(epoch=ep, admission_id=claimed.admission_id, generation=claimed.generation, outcome="completed",
               result={"final_response": "done"})
    with counted() as seen:                                            # another process: no session hint
        found = type(adm)(store).settled_result(admission_id=claimed.admission_id)
    assert len(seen) == 1 and seen[0] == _sql("admissions.result.row")
    assert (found.record, found.result) == (adm.get(admission_id=claimed.admission_id), {"final_response": "done"})
    with counted() as seen:                                            # this process: the live probe, then the row
        assert adm.settled_result(admission_id=claimed.admission_id).result == {"final_response": "done"}
    assert len(seen) == 2


# ------------------------------------------------------------------ WA-F13: list reads no stored result

def test_listing_reads_neither_the_stored_result_nor_the_digest(store):
    ep = epoch(store)
    session(store, "s1")
    adm = store.admissions
    for n in range(3):
        admit(adm, ep, f"r{n}", payload={"text": f"t{n}"})
    claimed = adm.claim(epoch=ep, session_id="s1")
    adm.settle(epoch=ep, admission_id=claimed.admission_id, generation=claimed.generation, outcome="completed",
               result={"final_response": "x" * 5000})
    for pending_only in (True, False):
        with counted() as seen:
            listed = adm.list(session_id="s1", pending_only=pending_only)
        assert len(seen) == 1
        for column in ("result_text", "result_sha256", "payload_digest"):
            assert column not in seen[0]
        assert listed == [adm.get(admission_id=r.admission_id) for r in listed]
    assert len(adm.list(session_id="s1", pending_only=False)) == 3


# ------------------------------------------------------------------ WA-F14: the ledger merge is a heap

class _Counting(dict):
    reads = 0

    def __getitem__(self, key: str) -> Any:
        if key == "admitted_at":
            type(self).reads += 1
        return super().__getitem__(key)


def _reference_order(rows: list[dict]) -> list[dict]:
    """The pre-fix merge: each session's rows by ordinal, the sessions interleaved by their next row's admission time."""
    queues: dict[str, list] = {}
    for row in sorted(rows, key=lambda r: (r["ordinal"], r["id"])):
        queues.setdefault(row["session_id"], []).append(row)
    out = []
    while queues:
        sid = min(queues, key=lambda s: (queues[s][0]["admitted_at"] or 0.0, queues[s][0]["id"]))
        out.append(queues[sid].pop(0))
        if not queues[sid]:
            del queues[sid]
    return out


def _rows(seed: int, n: int, sessions: int) -> list[dict]:
    rng = random.Random(seed)
    return [{"id": f"id{rng.randrange(10 ** 9):09d}-{i}", "session_id": f"s{rng.randrange(sessions)}",
             "ordinal": rng.randrange(1, 50), "admitted_at": rng.choice([None, 0.0, float(rng.randrange(20))])}
            for i in range(n)]


@pytest.mark.parametrize("seed", range(20))
def test_ledger_sorted_keeps_the_merge_order(seed):
    rows = _rows(seed, 120, 1 + seed % 9)
    assert [r["id"] for r in _admissions_rows.ledger_sorted(rows)] == [r["id"] for r in _reference_order(rows)]


def test_ledger_sorted_reads_each_head_a_bounded_number_of_times():
    rows = [_Counting(row) for row in _rows(7, 400, 100)]
    _Counting.reads = 0
    _admissions_rows.ledger_sorted(rows)
    assert _Counting.reads <= 2 * len(rows)                            # was a min() over every queue per row


def _member(store, session_id: str, owner: str) -> None:
    """A lineage member that is its own session, its origin naming the conversation's creation id as its chat (a local
    conversation's later rows are their own session rows, as a compression child is)."""
    store.sessions.create(NewSession(SessionId(session_id), "cli"))
    raw(store, "UPDATE session_origins SET chat_id = ? WHERE session_id = ?", (owner, session_id))
    assert raw(store, "SELECT chat_id FROM session_origins WHERE session_id = ?", (session_id,)) == [(owner,)]


# ------------------------------------------------------------------ WA-F15: binding marks read no receipt text

def test_binding_marks_probe_existence_and_lineage_without_the_receipt_text(store):
    epoch_ = begin(store)
    binding, _ = reserve(store, epoch_)
    owner = str(binding.session_id)
    _member(store, "seg", owner)
    set_receipt(store, owner, lineage=[owner, "seg"])
    with counted() as seen:
        marks = store.bindings.binding_marks(SessionId(owner), lineage_of=SessionId("seg"))
    assert (marks.policy, marks.legacy, marks.lineage_owner) == (True, False, owner)
    assert _sql("bindings.receipt") not in seen
    assert _sql("bindings.receipt.exists") in seen and _sql("bindings.lineage.holds") in seen
    assert store.bindings.binding_marks(SessionId("nobody"), lineage_of=SessionId("seg")).policy is False


def test_lineage_membership_matches_the_decoded_lineage(store):
    epoch_ = begin(store)
    binding, _ = reserve(store, epoch_)
    owner = str(binding.session_id)
    for alias in ("seg", "seg-2", "5"):
        _member(store, alias, owner)
    # Only text entries are members: a number, a nested list or an object holding the id never matches it.
    for lineage, expected in (([owner, "seg"], {"seg": owner, "seg-2": "seg-2", "5": "5"}),
                              ([owner, 5, ["seg-2"], {"seg": 1}], {"seg": "seg", "seg-2": "seg-2", "5": "5"}),
                              ("not-a-list", {"seg": "seg", "seg-2": "seg-2", "5": "5"})):
        set_receipt(store, owner, lineage=lineage)
        assert {sid: store.bindings.lineage_owner(SessionId(sid)) for sid in expected} == expected


def test_a_receipt_with_a_duplicated_lineage_member_reads_as_json_loads_reads_it(store):
    # Astra R1 F1: json.loads keeps the last of duplicated members, SQLite reads the first.
    epoch_ = begin(store)
    binding, _ = reserve(store, epoch_)
    owner = str(binding.session_id)
    _member(store, "seg", owner)
    receipt = json.loads(raw(store, "SELECT result_json FROM receipts WHERE key = ?", (f"create:{owner}",))[0][0])
    text = json.dumps(receipt)[:-1] + f', "lineage": ["{owner}", "seg"], "lineage": ["{owner}"]}}'
    assert json.loads(text)["lineage"] == [owner]
    raw(store, f"UPDATE receipts SET result_json = ?, {TYPED_SET} WHERE key = ?",
        (text, *receipt_typed_text(text), f"create:{owner}"))
    assert store.bindings.lineage_owner(SessionId("seg")) == "seg"
    text = json.dumps(receipt)[:-1] + f', "lineage": ["{owner}"], "lineage": ["{owner}", "seg"]}}'
    raw(store, f"UPDATE receipts SET result_json = ?, {TYPED_SET} WHERE key = ?",
        (text, *receipt_typed_text(text), f"create:{owner}"))
    assert store.bindings.lineage_owner(SessionId("seg")) == owner


# ------------------------------------------------------------------ WA-F4: a tip not ended by compression

def test_compression_adoptable_reads_no_node_for_a_tip_not_ended_by_compression(store):
    epoch_ = begin(store)
    binding, reserved = reserve(store, epoch_)
    with counted() as seen:
        assert store.bindings.compression_adoptable(reserved.binding) is False
    assert _sql("sessions.nodes") not in seen and len(seen) == 1
    owner = str(binding.session_id)
    _compress(store, owner, "c1", route=binding.route, owner=owner, user="user-1")
    with counted() as seen:
        assert store.bindings.compression_adoptable(reserved.binding) is True
    assert _sql("sessions.nodes") in seen                              # a compression-ended tip walks its chain


def test_the_end_reason_probe_agrees_with_the_node(store):
    from persistence.sqlite_v2.authority._bindings_lineage import _ended_by_compression
    from persistence.sqlite_v2.conversation._session_graph import nodes
    store.sessions.create(NewSession(SessionId("a"), "cli"))
    store.sessions.create(NewSession(SessionId("a-2"), "cli"))
    store.sessions.end(SessionId("a-2"), "compression")
    store.sessions.create(NewSession(SessionId("a-3"), "cli"))
    with store.holder().read() as conn:
        for node_id in ("a", "a-2", "a-3", "missing", ""):
            node = nodes(conn, [node_id]).get(node_id) if node_id else None
            expected = node is not None and node.end_reason == "compression"
            assert _ended_by_compression(conn, node_id) is expected, node_id


# ------------------------------------------------------------------ WA-F7: boot reads extract each target once

@pytest.mark.parametrize("name, paths", [("bindings.boot_ids", ("r.r_target",)),
                                         ("bindings.moved_receipts", ("r.r_target", "r.r_route"))])
def test_boot_reads_extract_each_receipt_field_once(name, paths):
    sql = _sql(name)
    for path in paths:
        assert sql.count(path) == 1, (name, path)
    assert "MATERIALIZED" in sql


def test_boot_and_hand_off_reads_answer_as_before(store):
    epoch_ = begin(store)
    first, _ = reserve(store, epoch_)
    second, _ = reserve(store, epoch_, request="req-2")
    owner = str(second.session_id)
    _compress(store, owner, "c2", route="another-route", owner=owner, user="user-1")
    set_receipt(store, owner, target="c2")
    assert sorted(store.bindings.boot_session_ids()) == sorted([first.session_id, second.session_id])
    handed = store.bindings.release_handed_off_receipts(epoch=epoch_, lanes=frozenset({"cli"}))
    assert handed == {owner: ("c2", "cli")}
    assert store.bindings.local_session_ids() == [first.session_id]


# ------------------------------------------------------------------ WA-F3: lineage checks copy no policy

def test_lineage_checks_never_round_trip_the_policy(store, monkeypatch):
    epoch_ = begin(store)
    binding, reserved = reserve(store, epoch_, policy={"config_json": "x" * 20000})
    owner = str(binding.session_id)
    monkeypatch.setattr(bindings_module, "receipt_of", lambda _b: pytest.fail("receipt_of copies the policy"))
    assert store.bindings.validate_lineage(reserved.binding) == owner
    assert store.bindings.compression_adoptable(reserved.binding) is False
    assert store.bindings.restorable(reserved.binding) == reserved.binding
    _compress(store, owner, "c1", route=binding.route, owner=owner, user="user-1")
    restored = store.bindings.restorable(reserved.binding)
    assert (restored.current_target, restored.lineage, restored.policy) == ("c1", (owner, "c1"),
                                                                             reserved.binding.policy)


def test_restorable_returns_a_binding_detached_from_the_passed_one(store):
    # Astra R1 F4: the result shares no mapping with the passed binding.
    _binding, reserved = reserve(store, begin(store))
    passed = reserved.binding
    before = (json.dumps(passed.entry, sort_keys=True), json.dumps(passed.policy, sort_keys=True))
    restored = store.bindings.restorable(passed)
    assert restored == passed
    restored.entry["origin"]["chat_type"] = "changed"
    restored.policy["model"] = "changed"
    assert (json.dumps(passed.entry, sort_keys=True), json.dumps(passed.policy, sort_keys=True)) == before


def test_validate_lineage_still_refuses_a_lineage_member_that_is_no_string(store):
    # Astra R1 F2: the judged view keeps the binding's own member types, so a non-text member is refused.
    epoch_ = begin(store)
    binding, reserved = reserve(store, epoch_)
    owner = str(binding.session_id)
    _compress(store, owner, "5", route=binding.route, owner=owner, user="user-1")
    good = reserved.binding.__class__(**{**{f: getattr(reserved.binding, f) for f in (
        "profile_id", "principal_id", "request_id", "session_id", "route", "policy")},
        "entry": {**reserved.binding.entry, "session_id": "5"}, "lineage": (owner, "5")})
    assert store.bindings.validate_lineage(good) == "5"
    bad = good.__class__(**{**{f: getattr(good, f) for f in (
        "profile_id", "principal_id", "request_id", "session_id", "route", "policy", "entry")},
        "lineage": (owner, 5)})                                        # the target is the text "5", the member 5
    with pytest.raises(Exception) as caught:
        store.bindings.validate_lineage(bad)
    assert getattr(caught.value, "reason", None) == "storage_unavailable"


# ------------------------------------------------------------------ WA-F16: migrate.status reads the header once

@pytest.mark.parametrize("app_id, store_kind", [(_ddl.STAMPS["state.db"].application_id, "sqlite-v2"),
                                                (0, "legacy")])
def test_status_reads_the_state_db_header_once(tmp_path, monkeypatch, app_id, store_kind):
    home = tmp_path / "home"
    home.mkdir()
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute(f"PRAGMA application_id = {app_id}")
        conn.execute("CREATE TABLE t(x)")
    conn.close()
    reads: list[Path] = []
    original = _preflight.header
    monkeypatch.setattr(_preflight, "header", lambda path: reads.append(path) or original(path))
    assert _engine.status(home)["store"] == store_kind
    assert reads == [home / "state.db"]


def test_status_finds_a_young_stamp_in_the_wal(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    keep = sqlite3.connect(home / "state.db")
    try:
        keep.execute("PRAGMA journal_mode = wal")
        keep.execute("PRAGMA wal_autocheckpoint = 0")
        keep.execute("CREATE TABLE t(x)")
        keep.commit()
        sqlite3.connect(home / "state.db").execute("PRAGMA wal_checkpoint(FULL)").close()
        keep.execute(f"PRAGMA application_id = {_ddl.STAMPS['state.db'].application_id}")
        keep.commit()
        assert _preflight.application_id(home / "state.db") == 0          # the header has not seen the stamp yet
        assert _preflight.is_v2(home / "state.db")
        assert _engine.status(home)["store"] == "sqlite-v2"
    finally:
        keep.close()
