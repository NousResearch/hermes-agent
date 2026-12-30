"""Group F of the python pass (spec 036): the admission ledger's Python work removed. Each test pins the work a ledger
line removed (a statement, a decode, a transaction) so it fails if the work comes back, and checks the answer the
removed work gave is unchanged on the data shapes it reads.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import pytest

from persistence.sqlite_v2.authority import _local
from persistence.sqlite_v2.authority import _admissions_rows
from persistence.sqlite_v2.authority._admissions_rows import physical_target, runtime_lineage
from persistence.sqlite_v2.ddl.state import receipt_typed
from persistence import AuthorityRefusal
from persistence.core.errors import FenceStale, UnknownExecution
from tests.persistence_sqlite_v2 import test_admissions_v2 as av2
from tests.persistence_sqlite_v2.test_admissions_v2 import (
    _clean_registry, admit, counted, epoch, raw, retire, run, session,
)

# The fixtures of ``test_admissions_v2``, bound here so this module's tests resolve them.
adm = av2.adm
backend = av2.backend
home = av2.home
store = av2.store

P = "telegram:dm:501"
_BODY_READ = "SELECT result_json FROM receipts"


def body_reads(seen: list[str]) -> list[str]:
    """The statements among ``seen`` that read a stored receipt body."""
    return [sql for sql in seen if _BODY_READ in sql]


def put_create(store: Any, creation_id: str, text: str) -> None:
    """A creation receipt as the provider's writers store one: the body text and its typed cells."""
    raw(store, "INSERT INTO receipts(key, kind, session_id, result_json, created_at, r_session_id, r_lineage, r_target, "
               "r_route, r_operation, r_status, r_revision, r_branched) VALUES ('create:' || ?, 'create', ?, ?, 0, ?, ?, "
               "?, ?, ?, ?, ?, ?)", (creation_id, creation_id, text, *receipt_typed(json.loads(text), text)))


# ------------------------------------------------------------------ the decoded receipt's answers (base semantics)

def _decoded(texts: dict[str, str], creation_id: str) -> Optional[dict[str, Any]]:
    text = texts.get(creation_id)
    value = None if text is None else json.loads(text)
    return value if isinstance(value, dict) else None


def _target_of(receipt: dict[str, Any], owner: str) -> str:
    entry = receipt.get("entry")
    target = entry.get("session_id") if isinstance(entry, dict) else None
    if isinstance(target, str) and target:
        return target
    lineage = receipt.get("lineage")
    if isinstance(lineage, list) and lineage and isinstance(lineage[-1], str) and lineage[-1]:
        return lineage[-1]
    return owner


def _lineage_of(receipt: dict[str, Any], creation_id: str) -> list[str]:
    lineage = receipt.get("lineage", [creation_id])
    return [sid for sid in lineage if isinstance(sid, str)] if isinstance(lineage, list) else [creation_id]


def decoded_physical(texts: dict[str, str], sid: str) -> str:
    receipt = _decoded(texts, sid)
    return sid if receipt is None else _target_of(receipt, sid)


def decoded_runtime(texts: dict[str, str], sid: str, owner: Optional[str]) -> set[str]:
    targets = {sid, decoded_physical(texts, sid)}
    if owner and owner != sid:
        receipt = _decoded(texts, owner)
        lineage = receipt.get("lineage", [owner]) if receipt is not None else None
        if receipt is not None and isinstance(lineage, list) and sid in lineage:
            targets |= {owner, _target_of(receipt, owner)}
    return targets


def decoded_owner(texts: dict[str, str], sid: str, owner: Optional[str]) -> str:
    if _decoded(texts, sid) is not None:
        return sid
    if owner and owner != sid:
        receipt = _decoded(texts, owner)
        if receipt is not None and sid in _lineage_of(receipt, owner):
            return owner
    return sid


def decoded_ids(texts: dict[str, str], sid: str, owner: Optional[str]) -> set[str]:
    found = decoded_owner(texts, sid, owner)
    receipt = _decoded(texts, found)
    ids = {sid, found}
    if receipt is not None:
        ids.update(_lineage_of(receipt, found))
        entry = receipt.get("entry")
        target = entry.get("session_id") if isinstance(entry, dict) else None
        if isinstance(target, str) and target:
            ids.add(target)
    return ids


_POLICY = {"request_json": "x" * 4096}

# Owner ``o1``'s creation receipt in every shape the typed cells must answer as the decoded body did; the segment ``seg``
# carries ``o1`` as its origin chat.
RECEIPT_SHAPES = {
    "entry target": {"entry": {"session_id": "t9"}, "lineage": ["o1", "seg"], "policy": _POLICY},
    "empty entry target": {"entry": {"session_id": ""}, "lineage": ["o1", "seg"]},
    "number entry target": {"entry": {"session_id": 7}, "lineage": ["o1", "seg", "t3"]},
    "entry not an object": {"entry": ["t9"], "lineage": ["o1", "seg"]},
    "last segment empty": {"entry": {}, "lineage": ["o1", "seg", ""]},
    "last segment a number": {"lineage": ["o1", "seg", 5]},
    "lineage mixed": {"lineage": ["o1", 3, None, "seg", {"a": 1}, "t4"]},
    "lineage absent": {"entry": {"session_id": "t9"}},
    "lineage not a list": {"lineage": {"seg": True}, "entry": {"session_id": "t9"}},
    "lineage empty": {"lineage": []},
    "segment not named": {"lineage": ["o1", "other"], "entry": {"session_id": "t9"}},
    "escaped ids": {"lineage": ["o1", "seg", "t\u00e9\\\"x"], "entry": {"session_id": "\u00e9t"}},
}


def _texts(shape: str) -> dict[str, str]:
    body = RECEIPT_SHAPES[shape]
    return {"o1": json.dumps(body, indent=1 if shape == "escaped ids" else None)}


def _seed(store: Any, ep: int, texts: dict[str, str]) -> None:
    session(store, "o1", source="cli")
    session(store, "seg", source="cli", chat_id="o1")
    session(store, "plain")
    for creation_id, text in texts.items():
        put_create(store, creation_id, text)
    assert raw(store, "SELECT chat_id FROM session_origins WHERE session_id = 'seg'") == [("o1",)]


# ------------------------------------------------------------------ L14 G1, L68 WA-F9: the claim reads the typed cells

def test_claim_decodes_no_create_receipt(store: Any, adm: Any):
    """A claim on a local segment reads its own and its owner's receipt cells by the covering
    index; no statement of the claim reads a stored receipt body."""
    ep = epoch(store)
    _seed(store, ep, _texts("entry target"))
    admit(adm, ep, "r1", sid="seg")
    with counted() as seen:
        claimed = adm.claim(epoch=ep, session_id="seg")
    assert claimed and claimed.request_id == "r1"
    assert body_reads(seen) == []
    assert sum(_local._CELLS in sql for sql in seen) == 2          # the segment (none) and its owner


@pytest.mark.parametrize("shape", sorted(RECEIPT_SHAPES))
def test_typed_cells_answer_as_the_decoded_receipt(store: Any, shape: str):
    """The physical target and the runtime lineage from the typed cells equal the decoded body's, for every shape of
    entry and lineage (no compression link joins anything here, so the relatives are the targets)."""
    ep = epoch(store)
    texts = _texts(shape)
    _seed(store, ep, texts)
    with store.holder().read() as conn:
        for sid in ("o1", "seg", "plain", "nobody"):
            assert physical_target(conn, sid) == decoded_physical(texts, sid), sid
        assert runtime_lineage(conn, "seg") == decoded_runtime(texts, "seg", "o1")
        assert runtime_lineage(conn, "o1") == decoded_runtime(texts, "o1", None)


def test_a_duplicated_member_reads_as_the_decoded_body(store: Any):
    """A body with a duplicated top-level member: the typed cells hold the last, as ``json.loads`` keeps it."""
    ep = epoch(store)
    text = '{"lineage": ["o1"], "entry": {"session_id": "t1"}, "lineage": ["o1", "seg"], "entry": {"session_id": "t2"}}'
    texts = {"o1": text}
    _seed(store, ep, texts)
    with store.holder().read() as conn:
        assert physical_target(conn, "o1") == decoded_physical(texts, "o1") == "t2"
        assert runtime_lineage(conn, "seg") == decoded_runtime(texts, "seg", "o1") == {"seg", "o1", "t2"}


def test_a_lone_surrogate_target_answers_as_the_decoded_body(store: Any):
    """The typed target holds U+FFFD where the body holds a lone surrogate; the cells then read the
    body, so the physical target and the conversation ids are the decoded body's."""
    ep = epoch(store)
    texts = {"o1": json.dumps({"entry": {"session_id": "\ud800"}, "lineage": ["o1", "seg"]})}
    _seed(store, ep, texts)
    session(store, "\ufffd")
    with store.holder().read() as conn:
        assert physical_target(conn, "o1") == decoded_physical(texts, "o1") == "\ud800"
        assert _local.local_lineage_ids(conn, "seg") == decoded_ids(texts, "seg", "o1")


# ------------------------------------------------------------------ L18 G5: existence without a decode, the owner read once

def test_lineage_ids_decode_nothing_and_read_the_owner_once(store: Any):
    """A segment's conversation ids read the segment's receipt cells (none) and its owner's once; no receipt
    body is decoded."""
    ep = epoch(store)
    _seed(store, ep, _texts("entry target"))
    with store.holder().read() as conn, counted() as seen:
        ids = _local.local_lineage_ids(conn, "seg")
    assert ids == {"seg", "o1", "t9"}
    assert body_reads(seen) == []
    assert sum(_local._CELLS in sql for sql in seen) == 2
    assert len(seen) == 3                                            # the two receipt cells and the origin chat


def test_an_owner_reads_its_receipt_once(store: Any):
    ep = epoch(store)
    _seed(store, ep, _texts("entry target"))
    with store.holder().read() as conn, counted() as seen:
        assert _local.local_lineage_ids(conn, "o1") == {"o1", "seg", "t9"}
        assert _local.local_lineage_owner(conn, "o1") == "o1"
    assert body_reads(seen) == [] and len(seen) == 2


@pytest.mark.parametrize("shape", sorted(RECEIPT_SHAPES))
def test_owner_and_ids_answer_as_the_decoded_receipt(store: Any, shape: str):
    ep = epoch(store)
    texts = _texts(shape)
    _seed(store, ep, texts)
    owners = {"o1": None, "seg": "o1", "plain": None, "nobody": None}
    with store.holder().read() as conn:
        for sid, owner in owners.items():
            assert _local.local_lineage_owner(conn, sid) == decoded_owner(texts, sid, owner), sid
            assert _local.local_lineage_ids(conn, sid) == decoded_ids(texts, sid, owner), sid


# ------------------------------------------------------------------ L16 G3: a claim that finds its head opens no snapshot

def snapshots(store: Any, monkeypatch: Any) -> list[bool]:
    """The ``snapshot`` flag of every read lease the store's holder lends from here on."""
    holder = store.holder()
    flags: list[bool] = []
    lend = holder.read

    def read(*, snapshot: bool = False, **kw: Any) -> Any:
        flags.append(snapshot)
        return lend(snapshot=snapshot, **kw)
    monkeypatch.setattr(holder, "read", read)
    return flags


def test_a_claim_that_finds_its_head_reads_it_without_a_transaction(store: Any, adm: Any, monkeypatch: Any):
    """The probe that finds a queued head is one statement on a reader without BEGIN and ROLLBACK; the write
    reads the turns and the live workers in one statement."""
    ep = epoch(store)
    session(store, "s1")
    admit(adm, ep, "r1")
    flags = snapshots(store, monkeypatch)
    with counted() as seen:
        claimed = adm.claim(epoch=ep, session_id="s1")
    assert claimed and claimed.request_id == "r1"
    assert flags == [False]
    # the probe; then the write as at base: the facts, the session's receipt cells, its origin, its relatives, the live
    # workers, the generation, the start, and the turn clock's sync over the relatives already read (main 6e15c2a9328)
    assert len(seen) == 9, seen


def test_a_claim_that_finds_no_head_judges_in_one_snapshot(store: Any, adm: Any, monkeypatch: Any):
    """No queued head: every check runs in one read snapshot, in as many statements as before (the probe, the
    lineage reads, the turns and workers together), and no write transaction opens."""
    ep = epoch(store)
    session(store, "s1")
    flags = snapshots(store, monkeypatch)
    with counted() as seen:
        assert adm.claim(epoch=ep, session_id="s1") is None
    assert flags == [False, True]
    assert len(seen) == 5, seen
    run(store, "w1", "s1", ep, 1, status="running")
    admit(adm, ep, "r1")
    assert adm.claim(epoch=ep, session_id="s1") is None                 # a live worker holds the session
    run(store, "w2", "s1", ep, 1, status="unknown")
    with pytest.raises(UnknownExecution):
        adm.claim(epoch=ep, session_id="s1")


def test_a_refused_claim_does_no_more_work_than_before(store: Any, adm: Any):
    """A stale claim stops at the facts on the reader (no head) or at the write's first statement (a
    head), as at base; the lineage is never read before the fences."""
    old = epoch(store)
    ep = epoch(store)
    session(store, "idle")
    session(store, "busy")
    admit(adm, ep, "r1", sid="busy")
    for sid, statements in (("idle", 1), ("busy", 2)):
        with counted() as seen:
            with pytest.raises(FenceStale):
                adm.claim(epoch=old, session_id=sid)
        assert len(seen) == statements, (sid, seen)


def test_a_callable_gate_is_asked_once_on_the_reader(store: Any, adm: Any):
    ep = epoch(store)
    session(store, "s1")
    asked: list[int] = []

    def gate() -> None:
        asked.append(1)
    assert adm.claim(epoch=ep, session_id="s1", gate=gate) is None
    assert len(asked) == 1


def test_the_head_answers_stay_as_they_were(store: Any, adm: Any):
    """The answers the probe and the write give: another head is ``False``, an unknown worker refuses on the write
    path as on the probe, a stale epoch refuses."""
    ep = epoch(store)
    session(store, "s1")
    first = admit(adm, ep, "r1")
    admit(adm, ep, "r2")
    assert adm.claim(epoch=ep, session_id="s1", head="nobody") is False
    assert adm.claim(epoch=ep, session_id="s1", head=None) is False
    run(store, "w1", "s1", ep, 1, status="unknown")
    with pytest.raises(UnknownExecution):
        adm.claim(epoch=ep, session_id="s1")
    raw(store, "DELETE FROM runs WHERE id = 'w1'")
    claimed = adm.claim(epoch=ep, session_id="s1", head=first.admission_id)
    assert claimed and claimed.admission_id == first.admission_id


# ------------------------------------------------------------------ L15 G2: one retiring UPDATE per settle

def _retires(seen: list[str]) -> list[str]:
    """The statements retiring a turn's own workers (the descendants' retirement, after a worker went, aside)."""
    return [sql for sql in seen if sql.lstrip().startswith("UPDATE runs SET status = 'terminal', ended_at = ?4")]


def test_a_settle_whose_turn_started_no_run_retires_in_one_update(store: Any, adm: Any):
    """The settle of a turn that started no worker runs one retiring UPDATE ... RETURNING, not two."""
    ep = epoch(store)
    session(store, "s1")
    admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    with counted() as seen:
        settled = adm.settle(epoch=ep, admission_id=claimed.admission_id, generation=claimed.generation,
                             outcome="completed", result={"k": 1})
    assert settled.status == "terminal"
    assert len(_retires(seen)) == 1


def test_the_one_update_retires_the_session_and_the_moved_runs(store: Any, adm: Any):
    """The workers on the turn's session and those a compression moved elsewhere that the turn started both go
    terminal in the one statement; a run of another generation or epoch, or another turn's, stays live."""
    old = epoch(store)
    ep = epoch(store)
    session(store, "s1")
    session(store, "child")
    admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    gen = claimed.generation
    run(store, "on-session", "s1", ep, gen)
    run(store, "other-gen", "s1", ep, gen + 1)
    run(store, "moved", "child", ep, gen)
    run(store, "moved-other-turn", "child", ep, gen)
    run(store, "moved-old-epoch", "child", old, gen)
    raw(store, "UPDATE runs SET origin_turn_id = ? WHERE id IN ('moved', 'moved-old-epoch')", (claimed.admission_id,))
    another = admit(adm, ep, "r2", sid="child")
    raw(store, "UPDATE runs SET origin_turn_id = ? WHERE id = 'moved-other-turn'", (another.admission_id,))
    with counted() as seen:
        adm.settle(epoch=ep, admission_id=claimed.admission_id, generation=gen, outcome="completed")
    assert len(_retires(seen)) == 1
    states = dict(raw(store, "SELECT id, status FROM runs"))
    assert states == {"on-session": "terminal", "moved": "terminal", "other-gen": "running",
                      "moved-other-turn": "running", "moved-old-epoch": "running"}


# ------------------------------------------------------------------ L69 WA-N1: an identity miss runs one statement

def test_an_identity_miss_is_one_statement_without_a_snapshot(store: Any, adm: Any, monkeypatch: Any):
    """``find`` reads the identity once; the resolve whose answer could not change the result, and the
    BEGIN and ROLLBACK it alone justified, are gone."""
    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "r1")
    flags = snapshots(store, monkeypatch)
    for sid, request, found in (("s1", "r1", record.admission_id), ("s1", "nope", None), ("ghost", "r1", None)):
        with counted() as seen:
            got = adm.find(principal_id=record.principal_id, session_id=sid, request_id=request)
        assert (got.admission_id if got else None) == found
        assert len(seen) == 1, seen
    assert flags == [False, False, False]


# ------------------------------------------------------------------ L70 WA-N3: get reads the record's columns only

def test_get_reads_no_stored_result(store: Any, adm: Any):
    """``get`` of a settled turn with an inline result reads the record's columns, never ``result_text``,
    ``result_sha256`` or ``payload_digest``; the record is the one the settle returned."""
    ep = epoch(store)
    session(store, "s1")
    admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    settled = adm.settle(epoch=ep, admission_id=claimed.admission_id, generation=claimed.generation,
                         outcome="completed", result={"reply": "y" * 2048})
    assert raw(store, "SELECT result_text IS NOT NULL FROM turns WHERE id = ?", (claimed.admission_id,)) == [(1,)]
    with counted() as seen:
        got = adm.get(admission_id=claimed.admission_id)
    assert got == settled
    assert len(seen) == 1
    assert not any(column in seen[0] for column in ("result_text", "result_sha256", "payload_digest")), seen


def test_get_still_reads_a_tombstone_and_refuses_nothing(store: Any, adm: Any):
    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "r1")
    retire(store, record)
    got = adm.get(admission_id=record.admission_id)
    assert got is not None and got.admission_id == record.admission_id and got.payload == {}
    assert adm.get(admission_id="nobody") is None
    assert adm.get(admission_id=7) is None


# ------------------------------------------------------------------ L64 WA-F11: no encode, decode, encode for a digest

DIGEST_PAYLOADS = {
    "plain": {"text": "hi"},
    "client stamp": {"text": "hi", "surface_v1": {"client": {"app": "desk", "v": 3}, "mode": "chat"}},
    "client stamp alone": {"text": "hi", "surface_v1": {"client": "tui"}},
    "surface without stamp": {"text": "hi", "surface_v1": {"mode": "chat"}},
    "surface not an object": {"text": "hi", "surface_v1": ["client"]},
    "nested surface": {"text": "hi", "meta": {"surface_v1": {"client": "x"}}},
    "surface in a string": {"text": '"surface_v1": {"client": 1}'},
    "unicode and numbers": {"text": "h\u00e9 \u2603", "n": [1, 2.5, -0.0, 10 ** 30, True, None],
                            "surface_v1": {"client": "c", "z\u00e9": 1}},
    "tuples": {"items": (1, (2, 3)), "surface_v1": {"client": "c", "t": ("a",)}},
    "lone surrogate (escaped form)": {"text": "a\ud800b", "surface_v1": {"client": "c"}},
    "split pair (escaped form)": {"text": "\ud83d\ude00", "surface_v1": {"client": "c"}},
    "a number key": {"text": "hi", "m": {1: "one"}, "surface_v1": {"client": "c"}},
    "keys whose escapes sort differently": {'a"': 1, "a#": 2, "a\\": 3, "a\u00e9": 4, "A": 5,
                                            "surface_v1": {'c"': 1, "c#": 2, "client": "z"}},
    "empty surface": {"text": "hi", "surface_v1": {}},
    "surface a string": {"text": "hi", "surface_v1": "web"},
}


@pytest.mark.parametrize("name", sorted(DIGEST_PAYLOADS))
@pytest.mark.parametrize("intent", ["queue", "steer"])
def test_the_member_encoding_is_the_stored_text_and_its_digest(name: str, intent: str):
    """Every payload's stored text is ``encoded_payload``'s and its digest ``digest_of`` of that text, whichever
    path computes them."""
    payload = DIGEST_PAYLOADS[name]
    stored, canonical, digest = _admissions_rows.encoded_admission("s\u00e91", payload, intent)
    assert (stored, canonical) == _admissions_rows.encoded_payload(payload)
    assert digest == _admissions_rows.digest_of("s\u00e91", stored, intent)


class _Shifting(dict):
    """A caller's mapping that answers ``get`` with another ``surface_v1`` than its items hold."""

    def get(self, key: Any, default: Any = None) -> Any:
        return {"client": "late", "mode": "other"} if key == "surface_v1" else super().get(key, default)


def test_the_digest_is_the_stored_texts_whatever_the_mapping_answers():
    """The stored text and the digest come from the same member texts, read from the mapping's items as the encoder
    reads them: a mapping whose ``get`` answers otherwise stores what the base stored (review R1 F1), and its digest
    is of exactly that text."""
    payload = _Shifting({"text": "x", "surface_v1": {"client": "a"}})
    stored, _canonical, digest = _admissions_rows.encoded_admission("s1", payload, "queue")
    assert stored == _admissions_rows.encoded_payload(payload)[0] == '{"surface_v1":{"client":"a"},"text":"x"}'
    assert digest == _admissions_rows.digest_of("s1", stored, "queue")


def test_a_client_stamped_admit_never_decodes_its_payload_for_the_digest(store: Any, adm: Any,
                                                                                monkeypatch: Any):
    """Admitting a payload whose client stamp the digest drops computes the digest without decoding the
    stored text; only a payload whose stored value differs from the object (escaped surrogates, a non-string key)
    decodes it, because that value is what the digest is of."""
    calls: list[str] = []
    real = _admissions_rows.digest_of

    def spy(session_id: str, stored_payload: str, intent: str) -> str:
        calls.append(stored_payload)
        return real(session_id, stored_payload, intent)
    monkeypatch.setattr(_admissions_rows, "digest_of", spy)
    ep = epoch(store)
    session(store, "s1")
    first = admit(adm, ep, "r1", payload=DIGEST_PAYLOADS["client stamp"])
    admit(adm, ep, "r2", payload=DIGEST_PAYLOADS["surface without stamp"])
    assert calls == []
    # The retry from an updated app (another stamp) is the same request; another input is a conflict.
    again = dict(DIGEST_PAYLOADS["client stamp"], surface_v1={"client": {"app": "desk", "v": 4}, "mode": "chat"})
    assert admit(adm, ep, "r1", payload=again).admission_id == first.admission_id
    with pytest.raises(AuthorityRefusal) as refused:
        admit(adm, ep, "r1", payload=dict(again, text="other"))
    assert refused.value.reason == "admission_conflict"
    # A payload naming surface_v1 below the top or as a non-object (review R1 F5) is spliced too.
    admit(adm, ep, "r4", payload=DIGEST_PAYLOADS["nested surface"])
    admit(adm, ep, "r5", payload={"text": "hi", "surface_v1": "web"})
    admit(adm, ep, "r6", payload=DIGEST_PAYLOADS["surface in a string"])
    assert calls == []
    admit(adm, ep, "r3", payload=DIGEST_PAYLOADS["a number key"])
    assert len(calls) == 1
