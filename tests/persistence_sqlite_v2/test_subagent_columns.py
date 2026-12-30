"""``subagents.owed`` and ``subagents.unit_id`` (schema P2 row B1): the two columns the provider fills from the record
at every write, and the readers that use them in place of a JSON path.

- Every writing verb leaves both columns equal to the record's reading: ``owed`` to today's SQL predicate over the
  stored record (``OWED_IN_RECORD``) and to the decoded record, ``unit_id`` to ``json_extract`` of ``$.unit_id`` (type and
  value). The subagent ledger contract cases run here on sqlite-v2 with that check after every writing verb, and one
  sequence below calls every writing verb the repository has.
- The rewritten readers return the rows, in the order, the statements they replace returned, on a store that holds
  owed records and unit ids of every type a record can carry (the real store holds no owed record).
- A ``unit_id`` the column cannot hold as today's read returns it (an object, an array, an integer past 64 bits) is
  refused at the write: no writer builds one (``record_columns``), and this refusal fails if one ever does.
"""

from __future__ import annotations

import ast
import inspect
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import DelegationId, SessionId
from persistence.authority.coordination import OwnerStamp
from persistence.authority.subagents import (
    AutoRefusal, GaveUpCompletion, GiveUpOutcome, SubagentLimits, SubagentRecovery, SubagentState, SubagentWrite,
)
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2.authority import _subagents, coordination
from persistence.sqlite_v2.authority._subagents import OWED_IN_RECORD, SubagentLedgerVerbs, record_columns
from tests.contracts import _sqlite_v2_backend
from tests.contracts._scopes import profile_scope
from tests.contracts.authority import test_subagent_ledger_contract as ledger

S = SubagentState
T0 = 1_700_000_000.0
PID, BIRTH = 4242, 1_699_000_000
_SCOPES = (profile_scope("profile-a"), profile_scope("profile-b"))

#: The verbs that read only; every other public verb of the ledger writes a subagent record.
_READS = frozenset({"get_subagent", "list_inflight_subagents", "list_continuable_subagents", "list_pinned_subagents",
                    "list_auto_resume_candidates", "has_owed_subagents", "list_waiting_subagents",
                    "subagent_parent_superseded", "get_delegation_route"})
_WRITES = frozenset(name for name, _ in inspect.getmembers(SubagentLedgerVerbs, inspect.isfunction)
                    if not name.startswith("_") and name not in _READS) | {"recover_abandoned_delegations"}
_CHECKED: set[str] = set()


def out_of_step(path: Path) -> list[tuple]:
    """Each row whose columns differ from its record's reading, with what was read."""
    bad = []
    with closing(sqlite3.connect(path)) as conn:
        for sid, owed, unit, owed_today, unit_today, text in conn.execute(
                f"SELECT id, owed, unit_id, COALESCE({OWED_IN_RECORD}, 0), json_extract(record_text, '$.unit_id'),"
                " record_text FROM subagents"):
            promised, unsettled, unit_fill = record_columns(json.loads(text))
            owed_fill = conn.execute("SELECT COALESCE(?1 AND ?2, 0)", (promised, unsettled)).fetchone()[0]
            if not (owed == owed_today == owed_fill
                    and (type(unit), unit) == (type(unit_today), unit_today) == (type(unit_fill), unit_fill)):
                bad.append((sid, owed, owed_today, owed_fill, unit, unit_today, unit_fill))
    return bad


@pytest.fixture(autouse=True)
def _columns_checked_after_every_write(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in sorted(_WRITES):
        real = getattr(coordination.SQLiteV2CoordinationRepository, name)

        def checked(self: Any, *args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            out = _real(self, *args, **kwargs)
            path = Path(self._store.store_path)
            if path.exists():
                assert out_of_step(path) == [], _name
            _CHECKED.add(_name)
            return out
        monkeypatch.setattr(coordination.SQLiteV2CoordinationRepository, name, checked)


@pytest.fixture
def backend() -> Iterator[Any]:
    with _sqlite_v2_backend._open_sqlite_v2_backend(_SCOPES) as opened:
        yield opened


@pytest.fixture
def scope_a() -> Any:
    return _SCOPES[0]


coord = ledger.coord
store = ledger.store

# The subagent ledger contract cases, on sqlite-v2, each writing verb followed by the column check.
for _name, _case in inspect.getmembers(ledger, inspect.isfunction):
    if _name.startswith("test_"):
        globals()[f"{_name}__columns_in_step"] = _case
del _name, _case


# ── every writing verb, in one sequence ─────────────────────────────────────────────────────────────────────────


def _write(state: S = S.RESUMABLE, **document: Any) -> SubagentWrite:
    return SubagentWrite(state=state, pinned=True, stop_cause=None, owner_pid=PID, owner_started_at=BIRTH,
                         document={"goal": "g", **document}, expires_at=None)


def _put(coord: Any, sid: str, state: S = S.RESUMABLE, now: float = T0, **document: Any) -> None:
    assert coord.put_subagent(subagent_id=sid, write=_write(state, **document),
                              expected=coord.get_subagent(subagent_id=sid), now=now)


def _dispatch(coord: Any, did: str, *, origin: str = "sk", ui: str = "ui", parent: str = "p-1") -> None:
    coord.record_delegation_dispatch(delegation_id=DelegationId(did), origin_session=origin, origin_ui_session_id=ui,
                                     parent_session_id=SessionId(parent), dispatched_at=T0,
                                     owner=OwnerStamp(pid=1, started_at=1), task={"goal": "g"}, origin_session_id="os")


def _owed(coord: Any, sid: str) -> bool:
    return coord.get_subagent(subagent_id=sid).owed


def test_every_writing_verb_keeps_both_columns_in_step(store: Any) -> None:
    """Each writing verb once or more, on rows owed and not; the autouse check runs after every call, and the set of
    verbs called is the set the repository has."""
    coord = store.coordination
    store.sessions.create(NewSession(session_id=SessionId("p-1"), source="cli"))
    _CHECKED.clear()
    _dispatch(coord, "u-1")
    _put(coord, "a", auto_promised=True, unit_id="u-1")
    _put(coord, "num", S.EXPIRED, auto_promised=1, unit_id=7)
    _put(coord, "text", auto_promised="1abc", unit_id=-4)
    assert [_owed(coord, s) for s in ("a", "num")] == [True, True]
    # claim clears the debt; a hand-back with a promise restores it unless a give-up was recorded
    assert coord.claim_subagent(subagent_id="a", expected_state=S.RESUMABLE, owner_pid=PID, owner_started_at=BIRTH,
                                now=T0 + 1)
    coord.hand_back_subagent(subagent_id="a", state=S.RESUMABLE, promised=True, owner_pid=PID)
    assert _owed(coord, "a") is True
    route = coord.get_delegation_route(delegation_id=DelegationId("u-1"))
    report = GaveUpCompletion(unit_updated_at=route.updated_at, event={"delegation_id": "a-report"}, result={},
                              owner_pid=PID, owner_started_at=BIRTH)
    assert coord.give_up_auto_resume(subagent_id="a", reason="gave up", unit_id=DelegationId("u-1"), completion=report,
                                     now=T0 + 2) is GiveUpOutcome.RECORDED
    assert coord.claim_subagent(subagent_id="a", expected_state=S.RESUMABLE, owner_pid=PID, owner_started_at=BIRTH,
                                now=T0 + 3)
    coord.hand_back_subagent(subagent_id="a", state=S.RESUMABLE, promised=True, owner_pid=PID)
    assert coord.get_subagent(subagent_id="a").document["auto_promised"] is True and _owed(coord, "a") is False
    # a hand-back with no promise and one that refuses it
    _put(coord, "b", auto_promised=True, unit_id="u-1")
    assert coord.claim_subagent(subagent_id="b", expected_state=S.RESUMABLE, owner_pid=PID, owner_started_at=BIRTH)
    coord.hand_back_subagent(subagent_id="b", state=S.RESUMABLE, promised=None, owner_pid=PID)
    _put(coord, "b", auto_promised=True, unit_id="u-1")
    assert coord.claim_subagent(subagent_id="b", expected_state=S.RESUMABLE, owner_pid=PID, owner_started_at=BIRTH)
    assert coord.cancel_manual_subagent_claim(subagent_id="b", state=S.STOPPED, note="n", now=T0 + 4)
    coord.hand_back_subagent(subagent_id="b", state=S.RESUMABLE, promised=True, owner_pid=PID)
    assert _owed(coord, "b") is False
    # notes with and without a cancel, the expired cancel, the give-up on an owed row
    _put(coord, "c", auto_promised=True, unit_id="u-1")
    assert coord.note_subagent(subagent_id="c", note="later", now=T0 + 5) and _owed(coord, "c") is True
    assert coord.note_subagent(subagent_id="c", note="gone", state=S.SUPERSEDED, now=T0 + 6)
    assert _owed(coord, "c") is False
    assert coord.cancel_expired_subagent(subagent_id="num", note="n", now=T0 + 7) and _owed(coord, "num") is False
    _put(coord, "d", S.EXPIRED, auto_promised=True)
    assert coord.give_up_auto_resume(subagent_id="d", reason="r", unit_id=None, completion=None,
                                     now=T0 + 8) is not None
    assert _owed(coord, "d") is False
    # the automatic resume: claim, confirm, start, refusals
    _put(coord, "e", auto_promised=True, unit_id="u-1")
    claim = coord.claim_auto_resume(subagent_id="e", expected_attempts=0, parent_session_id=SessionId("p-1"),
                                    owner_pid=PID, owner_started_at=BIRTH, now=T0 + 9)
    assert claim.record is not None and coord.confirm_auto_start(subagent_id="e") is None
    assert coord.start_auto_resumed_run(
        subagent_id="e", write=_write(S.RUNNING, auto_promised=False, unit_id="u-1"),
        expected=coord.get_subagent(subagent_id="e"), owner_pid=PID, now=T0 + 10).written
    for kind in AutoRefusal:
        coord.settle_auto_refusal(subagent_id="e", claimed_at=claim.record.document["auto_last_at"], kind=kind,
                                  attempts=1, note="n", owner_pid=PID)
    # the running-record verbs, the session supersede, the dismiss, the limits, boot recovery
    _put(coord, "run", S.RUNNING, auto_promised=False, unit_id="u-1")
    assert coord.checkpoint_subagent(subagent_id="run", cwd="/x", repo_baselines={}, now=T0 + 11)
    assert coord.mark_subagents_gateway_shutdown(owner_pid=PID) >= 1
    _put(coord, "f", auto_promised=True, unit_id="u-1")
    assert coord.supersede_subagents_for_session(note="reset", session_key="sk") >= 1
    _put(coord, "g", auto_promised=True)
    assert coord.dismiss_subagent(expected=coord.get_subagent(subagent_id="g"), note="bye", now=T0 + 12) == "dismissed"
    coord.apply_subagent_limits(limits=SubagentLimits(ttl_hours=1.0, max_resumable=1), now=T0 + 10 ** 7)
    _put(coord, "dead", S.RUNNING, auto_promised=False)
    coord.recover_abandoned_delegations(recoveries=(), subagent_recoveries=(SubagentRecovery(
        subagent_id="dead", owner_pid=PID, owner_started_at=BIRTH,
        write=_write(S.RESUMABLE, auto_promised=True, unit_id="u-1")),))
    assert _owed(coord, "dead") is True
    assert _CHECKED == _WRITES


def test_a_unit_id_the_column_cannot_hold_is_refused_at_the_write(coord: Any) -> None:
    for unit in ({"a": 1}, [1], (1,), 2 ** 63, -(2 ** 63) - 1, 7.0, 2.5, -7.666989331142723e-292):
        with pytest.raises(ValueError, match="unit_id"):
            coord.put_subagent(subagent_id="x", write=_write(unit_id=unit), expected=None, now=T0)
        assert coord.get_subagent(subagent_id="x") is None
    for unit in ("u", "", 7, -(2 ** 63), 2 ** 63 - 1, True, False, None):
        _put(coord, f"ok-{unit!r}", unit_id=unit)
    assert record_columns({"unit_id": {"a": 1}}, strict=False)[2] is None
    # a real or wide auto_promised is read as SQL reads the stored number (the check runs after each put)
    for promised in (0.5, 0.0, -0.0, 5e-324, 1e300, 2 ** 64, -(2 ** 70), -7.666989331142723e-292):
        _put(coord, f"promised-{promised!r}", auto_promised=promised)


def test_a_promise_handed_back_to_a_record_that_is_no_object_owes_nothing(coord: Any) -> None:
    """``json_set`` leaves a record whose root is no object unchanged (a migrated body may be one), so the promise a
    hand-back sets does not land and the row stays not owed, as the record reads."""
    _put(coord, "arr", S.CLAIMED)
    with closing(sqlite3.connect(Path(coord._store.store_path))) as conn:
        conn.execute("UPDATE subagents SET record_text = '[]', owner_pid = ?1 WHERE id = 'arr'", (PID,))
        conn.commit()
    coord.hand_back_subagent(subagent_id="arr", state=S.RESUMABLE, promised=True, owner_pid=PID)
    assert (coord.get_subagent(subagent_id="arr").state, coord.has_owed_subagents()) == (S.RESUMABLE, False)


def _sites(tree: ast.AST) -> Iterator[tuple[str, ast.AST]]:
    """Every place a module sets a ``_delegation_unit_id`` attribute or a ``"unit_id"`` key: (what, the value)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(target, ast.Attribute) and target.attr == "_delegation_unit_id":
                    yield "attribute", node.value
                if (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "unit_id"):
                    yield "subscript", node.value
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "unit_id":
                    yield "dict", value
        elif isinstance(node, ast.Call) and any(k.arg == "unit_id" for k in node.keywords):
            yield "keyword", next(k.value for k in node.keywords if k.arg == "unit_id")


def test_the_only_producer_of_a_records_unit_id_is_the_string_the_batch_assigns() -> None:
    """The proof behind ``record_columns``' refusal, held as code: a subagent record's ``unit_id`` is set only from
    ``_delegation_unit_id`` (``agent/subagents/resumable.py``), assigned only from the batch's string unit id
    (``agent/subagents/batch.py``: the live delegation id, its ``-k`` suffix, or a new delegation id, which main
    03c49b530ea stores on the unit before any child starts). A new producer fails here and needs the proof extended
    before it ships."""
    root = Path(__file__).resolve().parents[2] / "agent"
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        for what, value in _sites(ast.parse(path.read_text(encoding="utf-8"))):
            found.setdefault(f"{path.relative_to(root.parent).as_posix()}:{what}", []).append(ast.unparse(value))
    producers = {k: v for k, v in found.items() if k.endswith((":attribute", ":dict", ":subscript"))}
    assert producers == {
        "agent/subagents/batch.py:attribute": ["unit.unit_id"],
        "agent/subagents/resumable.py:dict": ["getattr(child, '_delegation_unit_id', None)"],
    }
    batch = ast.parse((root / "subagents" / "batch.py").read_text(encoding="utf-8"))
    assigned = [ast.unparse(n.value) for n in ast.walk(batch) if isinstance(n, ast.Assign)
                and any((isinstance(t, ast.Name) and t.id == "unit_id")
                        or (isinstance(t, ast.Attribute) and t.attr == "unit_id") for t in n.targets)]
    assert assigned == [
        "batch.live_deleg_id if len(units) == 1 else f'{batch.live_deleg_id}-{k + 1}' if batch.live_deleg_id else None",
        "unit_id or _new_delegation_id()"]


@pytest.mark.parametrize("statistics", ["nostat1", "analyzed"])
def test_two_waiting_rows_come_back_in_the_order_they_did(coord: Any, statistics: str) -> None:
    """Two owed resumable rows, the later-updated one first by id: without statistics the base plan read them by
    ``updated_at``, with them it scanned by id. The readers whose order is their plan's keep it."""
    path = Path(coord._store.store_path)
    _dispatch(coord, "u-1")
    _put(coord, "a", now=T0 + 2, auto_promised=True, unit_id="u-1")
    _put(coord, "b", now=T0 + 1, auto_promised=True, unit_id="u-1")
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        if statistics == "analyzed":
            conn.execute("ANALYZE")
        for name in ("subagents.waiting", "subagents.session_children", "subagents.auto_candidates"):
            for binds in _BINDS[name]:
                assert _run(conn, _AFTER[name], binds) == _run(conn, _BEFORE[name], binds), (name, binds)


# ── the readers return today's rows and order ───────────────────────────────────────────────────────────────────

_OLD_OWED = OWED_IN_RECORD
# Main de82eedaba1: a claimed child keeps its unit's route too.
_OLD_KEEP = (
    "id NOT IN (SELECT json_extract(record_text, '$.unit_id') FROM subagents WHERE (state = 'claimed' "
    f"OR (state IN ('resumable', 'expired') AND {_OLD_OWED})) AND json_extract(record_text, '$.unit_id') IS NOT NULL)")
# Main b5f671e7db5: the cap counts and deletes settled rows only; a pending row is a report promise.
_OLD_SETTLED = f"state != 'running' AND delivery_state != 'pending' AND {_OLD_KEEP}"
_COLS = _subagents._COLUMNS
# The statements as they stood before the columns (the stack base), by registry name.
_BEFORE = {
    "subagents.continuable":
        "SELECT id FROM subagents WHERE state = 'resumable' AND COALESCE(json_extract(record_text, '$.unit_id'), "
        "json_extract(record_text, '$.delegation_id')) = ?1 ORDER BY created_at",
    "subagents.auto_candidates":
        f"SELECT {_COLS} FROM subagents WHERE state IN ('resumable', 'expired') "
        f"AND (state = 'resumable' OR {_OLD_OWED}) AND (?1 = 0 OR {_OLD_OWED}) ORDER BY updated_at",
    "subagents.has_owed": f"SELECT 1 FROM subagents WHERE state IN ('resumable', 'expired') AND {_OLD_OWED} LIMIT 1",
    "subagents.waiting":
        f"SELECT {_COLS} FROM subagents WHERE state = 'resumable' AND {_OLD_OWED} "
        "AND (expires_at IS NULL OR expires_at > ?1)",
    "subagents.limits.drop_expired":
        f"DELETE FROM subagents WHERE state = 'expired' AND updated_at < ?1 AND NOT COALESCE({_OLD_OWED}, 0)",
    "subagents.session_children":
        f"""SELECT id FROM subagents WHERE state IN ('claimed', 'resumable', 'expired')
          AND (state = 'claimed' OR (state = 'resumable' AND (?4 = 0 OR {_OLD_OWED}))
               OR (state = 'expired' AND {_OLD_OWED}))
          AND json_type(record_text, '$.unit_id') = 'text' AND json_extract(record_text, '$.unit_id') IN (
              SELECT d.id FROM delegations d WHERE (?1 != '' AND d.origin_route = ?1)
                  OR (?2 != '' AND d.origin_ui_session_id = ?2) OR (?3 != '' AND d.parent_session_id = ?3))""",
    "delegations.prune.delivered":
        f"DELETE FROM delegations WHERE delivery_state = 'delivered' AND updated_at < ?1 AND {_OLD_KEEP}",
    "delegations.prune.terminal_count": f"SELECT COUNT(*) FROM delegations WHERE {_OLD_SETTLED}",
    "delegations.prune.terminal_cap":
        f"""DELETE FROM delegations WHERE id IN (
            SELECT id FROM delegations WHERE {_OLD_SETTLED}
            ORDER BY CASE delivery_state WHEN 'delivered' THEN 0 ELSE 1 END, updated_at LIMIT ?1 + 0)""",
    "subagents.hand_back.read":
        "SELECT json_extract(record_text, '$.auto_cancel.state'), json_extract(record_text, '$.auto_cancel.note') "
        "FROM subagents WHERE id = ?1 AND state = 'claimed' AND (?2 IS NULL OR owner_pid = ?2)",
}
_AFTER = {
    "subagents.continuable": _subagents._CONTINUABLE, "subagents.auto_candidates": _subagents._CANDIDATES,
    "subagents.has_owed": _subagents._HAS_OWED, "subagents.waiting": _subagents._WAITING,
    "subagents.limits.drop_expired": _subagents._DROP_EXPIRED, "subagents.session_children": _subagents._SESSION_CHILDREN,
    "delegations.prune.delivered": coordination._PRUNE_DELIVERED,
    "delegations.prune.terminal_count": coordination._TERMINAL_COUNT,
    "delegations.prune.terminal_cap": coordination._TERMINAL_CAP, "subagents.hand_back.read": _subagents._CLAIMED_CANCEL,
}
_BINDS: dict[str, list[tuple]] = {
    "subagents.continuable": [(u,) for u in ("u-1", "u-2", "7", 7, 7.0, 8, "-3", -3, 1, "d-9", "x")],
    "subagents.auto_candidates": [(0,), (1,)],
    "subagents.has_owed": [()],
    "subagents.waiting": [(0.0,), (T0 + 50,), (T0 + 10 ** 6,)],
    "subagents.limits.drop_expired": [(T0 + 25,), (T0 + 10 ** 6,)],
    "subagents.session_children": [(sk, ui, p, promised) for sk, ui, p in (
        ("sk", "", ""), ("", "ui", ""), ("", "", "p-1"), ("sk-2", "", ""), ("", "", "p-2"), ("nobody", "", ""))
        for promised in (0, 1)],
    "delegations.prune.delivered": [(T0 + 10 ** 6,)],
    "delegations.prune.terminal_count": [()],
    "delegations.prune.terminal_cap": [(n,) for n in (0, 1, 3, 100)],
    "subagents.hand_back.read": [(sid, owner) for sid in ("clm-owed", "clm-gave", "clm-plain") for owner in (None, PID)],
}
# Record bodies by what they hold; each is put in several states (below).
_BODIES = {
    "owed-text": {"auto_promised": True, "unit_id": "u-1"},
    "owed-u2": {"auto_promised": True, "unit_id": "u-2"},
    "owed-int": {"auto_promised": True, "unit_id": 7},
    "owed-neg": {"auto_promised": 2, "unit_id": -3},
    "owed-word": {"auto_promised": "1abc", "unit_id": 8},
    "owed-real": {"auto_promised": 0.5, "unit_id": "u-2"},
    "not-owed-real": {"auto_promised": 0.0, "unit_id": "u-1"},
    "owed-bool": {"auto_promised": 1e300, "unit_id": True},
    "owed-none": {"auto_promised": True, "unit_id": None, "delegation_id": "d-9"},
    "owed-missing": {"auto_promised": True, "delegation_id": "u-1"},
    "owed-empty": {"auto_promised": True, "unit_id": ""},
    "gave": {"auto_promised": True, "auto_gave_up": "r", "unit_id": "u-1"},
    "gave-null": {"auto_promised": True, "auto_gave_up": None, "unit_id": "u-2"},
    "not-owed": {"auto_promised": False, "unit_id": "u-1"},
    "not-owed-word": {"auto_promised": "yes", "unit_id": "u-2"},
    "not-owed-list": {"auto_promised": [1], "unit_id": 7},
    "not-owed-obj": {"auto_promised": {}, "unit_id": "7"},
    "plain": {"unit_id": "u-1"},
}


def _seed_readers(coord: Any, path: Path) -> None:
    for did, origin, ui, parent in (("u-1", "sk", "ui", "p-1"), ("u-2", "sk-2", "", "p-2"), ("7", "sk", "", "p-1"),
                                    ("7.0", "sk", "", "p-1"), ("8", "sk", "", "p-1"), ("-3", "sk", "", "p-1"),
                                    ("-3.0", "sk-2", "", "p-2"), ("1", "sk-2", "", "p-2"), ("x", "sk", "ui", "p-1"),
                                    ("", "sk", "", "p-1")):
        _dispatch(coord, did, origin=origin, ui=ui, parent=parent)
    at = T0
    for state in (S.RESUMABLE, S.EXPIRED, S.CLAIMED, S.COMPLETED):
        for name, body in _BODIES.items():
            at += 1
            _put(coord, f"{state.value[:3]}-{name}", state, now=at, **body)
    _put(coord, "clm-owed", S.CLAIMED, now=at + 1, auto_promised=True, auto_cancel={"state": "stopped", "note": "n"})
    _put(coord, "clm-gave", S.CLAIMED, now=at + 2, auto_promised=True, auto_gave_up="r")
    _put(coord, "clm-plain", S.CLAIMED, now=at + 3)
    with closing(sqlite3.connect(path)) as conn:
        # every delegation terminal, some delivered, at spread times; created_at spread for the continuable sort
        conn.execute("UPDATE delegations SET state = 'completed', delivery_state = CASE WHEN COALESCE(unicode(id), 0) % 2 = 0"
                     " OR id = 'u-1' THEN 'delivered' ELSE 'pending' END, delivered_at = 1,"
                     " updated_at = ?1 + COALESCE(unicode(id), 0) + length(id)", (T0,))
        conn.execute("UPDATE subagents SET created_at = ?1 - length(id) * 3 + COALESCE(unicode(id), 0)", (T0,))
        conn.commit()


def _run(conn: sqlite3.Connection, sql: str, binds: tuple) -> list[tuple]:
    """A read's rows in order; a delete's effect (the ids left behind, rolled back)."""
    if not sql.lstrip().upper().startswith("DELETE"):
        return [tuple(r) for r in conn.execute(sql, binds).fetchall()]
    conn.execute("SAVEPOINT probe")
    try:
        conn.execute(sql, binds)
        return [tuple(r) for r in conn.execute(
            "SELECT 'subagents', id FROM subagents UNION ALL SELECT 'delegations', id FROM delegations ORDER BY 1, 2")]
    finally:
        conn.execute("ROLLBACK TO probe")
        conn.execute("RELEASE probe")


@pytest.mark.parametrize("statistics", ["nostat1", "analyzed"])
def test_the_rewritten_readers_return_todays_rows_in_todays_order(coord: Any, statistics: str) -> None:
    path = Path(coord._store.store_path)
    _seed_readers(coord, path)
    assert coord.has_owed_subagents() is True
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        if statistics == "analyzed":
            conn.execute("ANALYZE")
        returned = 0
        for name, before in _BEFORE.items():
            for binds in _BINDS[name]:
                old, new = _run(conn, before, binds), _run(conn, _AFTER[name], binds)
                if name == "subagents.hand_back.read":
                    assert [r[2] for r in new] == [int(r[0] is None) for r in conn.execute(
                        "SELECT json_extract(record_text, '$.auto_gave_up') FROM subagents WHERE id = ?1"
                        " AND state = 'claimed' AND (?2 IS NULL OR owner_pid = ?2)", binds)], (name, binds)
                    new = [r[:2] for r in new]
                assert new == old, (name, binds)
                returned += bool(old) and old != [(0,)]
        assert returned >= 30  # equal on rows, not on empty results only
