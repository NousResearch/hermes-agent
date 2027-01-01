"""Zero-mock Hypothesis properties: compression chain projection in the SQLite store and the compression lock table."""

from __future__ import annotations

import itertools
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import psutil
import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

from persistence.sqlite.conversation._store.compression import (
    _is_compression_child_row,
    _publish_child_session_row,
    get_compression_lineage,
    get_compression_tip,
    publish_compression_child,
    stamp_legacy_compression_chains,
)
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    get_session,
    list_sessions_rich,
    update_session_cwd,
)
from persistence.sqlite.gateway._routes import _COMPRESSION_LINEAGE_CTE
from persistence_assembly import Persistence, open_persistence, open_persistence_reader, profile_scope
from process_identity import holder_namespace_token
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session

# == Group B: compression lock table + compression-chain projection ==========================================
# Stand-ins (process boundary only):
#   * a live foreign holder is a real sleeping child process; a dead holder is a real child that already exited
#     and was reaped; an undecidable probe is a ``pid=`` too large for the OS probe (the real probe raises).
#   * statement and prepare counting use SQLite's own ``set_trace_callback`` / ``set_authorizer`` on the store's
#     real connection (no production function is replaced).
# Every example opens its own real SQLite store (``open_persistence``) inside its own TemporaryDirectory.
# Properties:
#   B1 lock machine: acquire/refresh/release/expire by live, dead, unstamped, undecidable, unstructured and own-process
#      holders on several sessions always agrees with a model (exclusive owner, per-session, expiry and kernel-proven
#      death reclaim, doubt and unstructured holders wait for TTL, holder accessor honours expiry).
#   B1b reclaim matrix: for every holder kind x (expired | live TTL), a challenger takes the lock exactly when it
#      expired or the holder's local PID is kernel-proven gone; other sessions are untouched.
#   B2 concurrent acquire on one session: exactly one of N racing threads wins and owns the lock.
#   B3 projection forest: tips, lineage, routing CTE and list projection (tip id/preview/cwd/end, root id, full
#      lineage ids, continuation kind, reset forks once, roots/mids/delegates hidden, broken chains raw, last-active
#      order ignores reset-fork activity) agree with the generated forest.
#   B4 a list page's statement count does not grow with the number of compression chains (one batched tip fetch).
#   B5 chat routes: markerless worker rows never continue, outrank, match or promote a chat; adopted rows continue.
#   B6 subagent chains: a worker's own chain (peer-stamped or not), a reset of a subagent row, and a parent whose
#      created_source predates the column all resolve; the legacy stamp restores the missing created_source.
#   B7 a reader on a store without ``created_source`` follows the chain and lists it, and learns the column is missing
#      once per walk (prepare count is independent of where in the chain the walk starts).

_B_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_B_ROUTE = dict(user_id="u1", session_key="agent:main:telegram:dm:42", chat_id="42", chat_type="dm")
_B_T0 = 1_700_000_000.0


@contextmanager
def _b_store() -> Iterator[Persistence]:
    with tempfile.TemporaryDirectory() as tmp, open_persistence(profile_scope(home=Path(tmp))) as store:
        yield store


# ── B1/B2: compression lock table ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _BHolder:
    name: str
    holder: str
    dead: bool


@pytest.fixture(scope="module")
def b_lock_holders() -> Iterator[tuple[_BHolder, ...]]:
    ns = holder_namespace_token()
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    assert not psutil.pid_exists(gone.pid)
    try:
        yield (
            _BHolder("own", f"pid={os.getpid()}{ns}:tid=1:agent=a:nonce=own", False),
            _BHolder("live", f"pid={live.pid}{ns}:tid=2:agent=b:nonce=live", False),
            _BHolder("dead", f"pid={gone.pid}{ns}:tid=3:agent=c:nonce=dead", True),
            _BHolder("dead_unstamped", f"pid={gone.pid}:tid=4:agent=d:nonce=unstamped", False),
            _BHolder("doubt", f"pid={2**31}{ns}:tid=5:agent=e:nonce=doubt", False),
            _BHolder("unstructured", "legacy_holder", False),
        )
    finally:
        live.kill()
        live.wait()


_B_LOCK_SESSIONS = ("s1", "s2", "")


def test_b_lock_table_agrees_with_model(b_lock_holders) -> None:
    pick_holder = st.sampled_from(b_lock_holders)
    pick_session = st.sampled_from(_B_LOCK_SESSIONS)

    class LockMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.stack = ExitStack()
            self.locks = self.stack.enter_context(_b_store()).coordination
            self.model: dict[str, tuple[_BHolder, bool]] = {}  # session -> (holder, expired)

        def teardown(self) -> None:
            self.stack.close()

        def _acquire(self, session: str, who: _BHolder, expired: bool) -> None:
            got = self.locks.try_acquire_compression_lock(session_id=session, holder=who.holder,
                                                         ttl_seconds=-1.0 if expired else 300.0)
            row = self.model.get(session)
            if not session:
                want = False
            elif row is None or row[1] or row[0].dead:  # free, expired, or its holder's death is kernel-proven
                self.model[session], want = (who, expired), True
            else:  # a live, doubtful, unstamped or unstructured holder keeps it; its own re-acquire changes nothing
                want = row[0] == who
            assert got is want, (session, who.name, row)

        @rule(session=pick_session, who=pick_holder, expired=st.booleans())
        def acquire(self, session, who, expired) -> None:
            self._acquire(session, who, expired)

        @rule(session=pick_session, first=pick_holder, second=pick_holder)
        def contend(self, session, first, second) -> None:
            self._acquire(session, first, False)
            self._acquire(session, second, False)

        @rule(session=pick_session, who=pick_holder, expired=st.booleans())
        def refresh(self, session, who, expired) -> None:
            got = self.locks.refresh_compression_lock(session_id=session, holder=who.holder,
                                                     ttl_seconds=-1.0 if expired else 300.0)
            row = self.model.get(session)
            want = bool(session) and row is not None and row[0] == who  # ownership by holder alone, even expired
            if want:
                self.model[session] = (who, expired)
            assert got is want

        @rule(session=pick_session, who=pick_holder)
        def release(self, session, who) -> None:
            self.locks.release_compression_lock(session_id=session, holder=who.holder)
            row = self.model.get(session)
            if session and row is not None and row[0] == who:
                del self.model[session]

        @invariant()
        def holder_matches(self) -> None:
            for session in _B_LOCK_SESSIONS:
                row = self.model.get(session)
                want = None if row is None or row[1] else row[0].holder
                assert self.locks.get_compression_lock_holder(session_id=session) == want, session

    run_state_machine_as_test(LockMachine, settings=settings(
        max_examples=4, stateful_step_count=20, deadline=None, phases=_B_PHASES))


_B_HOLDER_KINDS = ("own", "live", "dead", "dead_unstamped", "doubt", "unstructured")


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("kind", _B_HOLDER_KINDS)
@settings(max_examples=1, deadline=None, phases=_B_PHASES)
@given(nonce=st.text("abcdef0123456789", min_size=1, max_size=8), session=st.sampled_from(("s1", "s2")))
def test_b_lock_reclaim_needs_expiry_or_kernel_proof(b_lock_holders, kind, expired, nonce, session) -> None:
    """A held lock passes to another holder only when it expired or its holder's local PID is provably gone; a live
    PID, this process, an unstamped or undecidable PID and an unstructured holder all keep it until its TTL."""
    owner = {h.name: h for h in b_lock_holders}[kind]
    other = _BHolder("fresh", f"pid=525252:tid=9:agent=z:nonce={nonce}", False)
    with _b_store() as store:
        locks = store.coordination
        assert locks.try_acquire_compression_lock(session_id=session, holder=owner.holder,
                                                  ttl_seconds=-1.0 if expired else 300.0) is True
        assert locks.get_compression_lock_holder(session_id=session) == (None if expired else owner.holder)
        assert locks.try_acquire_compression_lock(session_id="s3", holder=other.holder) is True  # per session
        takes = expired or owner.dead
        assert locks.try_acquire_compression_lock(session_id=session, holder=other.holder) is takes
        assert locks.get_compression_lock_holder(session_id=session) == (other.holder if takes else owner.holder)
        assert locks.get_compression_lock_holder(session_id="s3") == other.holder


@settings(max_examples=3, deadline=None, phases=_B_PHASES)
@given(racers=st.integers(2, 8))
def test_b_concurrent_acquire_has_exactly_one_winner(racers: int) -> None:
    with _b_store() as store:
        locks = store.coordination
        barrier = threading.Barrier(racers)
        results: dict[str, bool] = {}
        guard = threading.Lock()

        def race(idx: int) -> None:
            barrier.wait()
            got = locks.try_acquire_compression_lock(session_id="contended", holder=f"thread_{idx}")
            with guard:
                results[f"thread_{idx}"] = got

        threads = [threading.Thread(target=race, args=(i,)) for i in range(racers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        winners = [name for name, got in results.items() if got]
        assert len(results) == racers and len(winners) == 1
        assert locks.get_compression_lock_holder(session_id="contended") == winners[0]


# ── B3/B4: compression-chain projection over a generated forest ───────────────────────────────────────────────


def _b_write(holder, sql: str, params=()) -> None:
    holder._execute_write(lambda conn: conn.execute(sql, params))


def _b_session(holder, sid: str, *, started: float, active: float, parent: str | None = None,
               model_config: dict | None = None, ended: float | None = None, end_reason: str | None = None,
               cwd: str | None = None) -> None:
    """A ``cli`` row with one user message ``msg <sid>``, its clock pinned: started, last active (row and message)."""
    extra = {} if parent is None else {"parent_session_id": parent}
    if model_config is not None:
        extra["model_config"] = model_config
    create_session(holder, sid, "cli", **extra)
    append_message(holder, sid, "user", f"msg {sid}")
    if cwd is not None:
        update_session_cwd(holder, sid, cwd)
    _b_write(holder, "UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=?, end_reason=? WHERE id=?",
             (started, active, ended, end_reason, sid))
    _b_write(holder, "UPDATE messages SET timestamp=? WHERE session_id=?", (active, sid))


@dataclass
class _BChain:
    name: str
    segments: int
    tip_ended: bool
    resets: tuple[int, ...]
    branch: bool
    delegate: bool
    slots: list[int] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [f"{self.name}s{i}" for i in range(self.segments)]

    @property
    def projected(self) -> bool:
        return self.segments > 1


@st.composite
def _b_forests(draw, max_chains: int = 3):
    chains = []
    for c in range(draw(st.integers(1, max_chains))):
        segments = draw(st.integers(1, 4))
        resets = tuple(sorted(draw(st.sets(st.integers(0, segments - 2), max_size=2)))) if segments > 1 else ()
        chains.append(_BChain(name=f"c{c}", segments=segments, tip_ended=draw(st.booleans()), resets=resets,
                              branch=draw(st.booleans()), delegate=segments > 1 and draw(st.booleans())))
    solos = draw(st.integers(0, 2))
    need = sum(c.segments + len(c.resets) + int(c.branch) for c in chains) + solos
    slots = draw(st.lists(st.integers(0, 5_000), unique=True, min_size=need, max_size=need))
    for chain in chains:
        take = chain.segments + len(chain.resets) + int(chain.branch)
        chain.slots, slots = sorted(slots[:take]), slots[take:]
    return chains, slots  # leftover slots are the solos'


def _b_at(slot: int) -> float:
    return _B_T0 + slot * 100.0


def _b_build_forest(holder, chains: list[_BChain], solo_slots: list[int]) -> dict[str, float]:
    """Write the forest; returns every listed row's expected last-active time (projected rows under the tip id)."""
    active: dict[str, float] = {}
    for chain in chains:
        ids, seg_slots, extra = chain.ids, chain.slots[:chain.segments], chain.slots[chain.segments:]
        for i, sid in enumerate(ids):
            last = i == len(ids) - 1
            start = _b_at(seg_slots[i])
            if not last:
                ended, reason = _b_at(seg_slots[i + 1]) - 1, "compression"
            elif chain.segments == 1:
                ended, reason = start + 2, "compression"  # a broken chain: compressed, no child
            else:
                ended, reason = (start + 1, "startup_orphan_reap") if chain.tip_ended else (None, None)
            _b_session(holder, sid, started=start, active=start + 1, parent=ids[i - 1] if i else None,
                       ended=ended, end_reason=reason, cwd=f"/w/{sid}")
        if chain.delegate:  # spawned and finished while the root was live
            root_start = _b_at(seg_slots[0])
            _b_session(holder, f"{chain.name}d", started=root_start + 0.2, active=root_start + 0.4, parent=ids[0],
                       ended=root_start + 0.4, end_reason="delegate_done")
        for j, seg in enumerate(chain.resets):
            sid = f"{chain.name}r{seg}"
            _b_session(holder, sid, started=_b_at(seg_slots[seg + 1]) - 0.5, active=_b_at(extra[j]), parent=ids[seg],
                       model_config={"_reset_from": ids[seg]}, ended=_b_at(extra[j]), end_reason="session_reset")
            active[sid] = _b_at(extra[j])
        if chain.branch:
            sid = f"{chain.name}b"
            _b_session(holder, sid, started=_b_at(seg_slots[0]) + 3, active=_b_at(extra[-1]), parent=ids[0],
                       model_config={"_branched_from": ids[0]})
            active[sid] = _b_at(extra[-1])
        active[ids[-1]] = _b_at(seg_slots[-1]) + (1 if chain.segments > 1 else 0)
    for n, slot in enumerate(solo_slots):
        _b_session(holder, f"solo{n}", started=_b_at(slot), active=_b_at(slot) + 1)
        active[f"solo{n}"] = _b_at(slot) + 1
    return active


_B_LEGACY_FOREST = (  # root -> mid -> reaped tip with a reset fork of mid (started first, active later) and a branch; a broken
    # chain; a chain whose root spawned a delegate
    [_BChain("c0", 3, True, (1,), True, False, [10, 20, 30, 60, 70]), _BChain("c1", 1, False, (), False, False, [5]),
     _BChain("c2", 2, False, (), False, True, [15, 25])],
    [40],  # a standalone session active between the tip and the reset fork
)


@settings(max_examples=7, deadline=None, phases=_B_PHASES)
@example(forest=_B_LEGACY_FOREST)
@given(forest=_b_forests())
def test_b_forest_tips_lineage_and_list_projection(forest) -> None:
    chains, solo_slots = forest
    with _b_store() as store:
        holder = raw_holder(store)
        active = _b_build_forest(holder, chains, solo_slots)

        # Tips and lineage: every segment resolves to the chain's tip; forks are their own conversation.
        for chain in chains:
            ids = chain.ids
            for sid in ids:
                assert get_compression_tip(holder, sid) == ids[-1]
            if not chain.delegate:
                for sid in ids:
                    assert get_compression_lineage(holder, sid) == ids
            for seg in chain.resets:
                fork = f"{chain.name}r{seg}"
                assert _is_compression_child_row(holder, get_session(holder, fork)) is False
                assert get_compression_lineage(holder, fork) == [fork]
                assert get_compression_tip(holder, fork) == fork
            if chain.branch:
                assert get_compression_lineage(holder, f"{chain.name}b") == [f"{chain.name}b"]

        # The routing lineage CTE climbs exactly the Python walk's ancestors: a tip names its whole lineage, a
        # middle segment its prefix, a reset fork or a branch only itself.
        sql = _COMPRESSION_LINEAGE_CTE + " SELECT id FROM compression_lineage"
        with holder._read_ctx() as conn:
            for chain in chains:
                forks = [f"{chain.name}r{r}" for r in chain.resets] + ([f"{chain.name}b"] if chain.branch else [])
                for i, start in enumerate([*chain.ids, *forks]):
                    cte = sorted(row[0] for row in conn.execute(sql, (start,)).fetchall())
                    want = chain.ids[:i + 1] if i < chain.segments else [start]
                    if start == chain.ids[-1] and not chain.delegate or i >= chain.segments:
                        want = get_compression_lineage(holder, start)
                    assert cte == sorted(want), start

        # The list surfaces each compressed conversation once, as its live tip.
        rows = list_sessions_rich(holder, source="cli", limit=50)
        by_id = {row["id"]: row for row in rows}
        assert len(by_id) == len(rows) and set(by_id) == set(active)
        for chain in chains:
            ids, row = chain.ids, by_id[chain.ids[-1]]
            if chain.projected:
                assert row["_lineage_root_id"] == ids[0] and row["_lineage_ids"] == ids
                assert row["continuation_kind"] == "compression"
                assert row["preview"].startswith(f"msg {ids[-1]}") and row["cwd"] == f"/w/{ids[-1]}"
                assert (row["end_reason"], row["ended_at"] is None) == (
                    ("startup_orphan_reap", False) if chain.tip_ended else (None, True))
            else:
                assert "_lineage_root_id" not in row and row["end_reason"] == "compression"
        for sid, row in by_id.items():
            if not any(c.projected and sid == c.ids[-1] for c in chains):
                assert (row.get("_lineage_ids"), row.get("continuation_kind")) == (None, None), sid

        # Last-active order ranks a lineage by its own tip, never by a reset fork's later activity.
        ordered = list_sessions_rich(holder, source="cli", limit=50, order_by_last_active=True)
        assert [row["id"] for row in ordered] == sorted(active, key=active.__getitem__, reverse=True)

        # Re-keying a resumed reset fork re-keys only the fork; re-keying a tip re-keys its whole chain.
        expect: dict[str, str] = {}
        for chain in chains:
            for seg in chain.resets:
                fork = f"{chain.name}r{seg}"
                store.routing.record_session_peer(fork, source="cli", user_id="u", session_key=f"k:{fork}",
                                                  chat_id=fork, chat_type="dm", include_compression_ancestors=True)
                expect[fork] = f"k:{fork}"
            tip = chain.ids[-1]
            store.routing.record_session_peer(tip, source="cli", user_id="u", session_key=f"k:{tip}", chat_id=tip,
                                              chat_type="dm", include_compression_ancestors=True)
            expect.update({sid: f"k:{tip}" for sid in chain.ids})
        with holder._read_ctx() as conn:
            keys = dict(conn.execute("SELECT id, session_key FROM sessions").fetchall())
        assert keys == {sid: expect.get(sid) for sid in keys}


def _b_list_statements(holder) -> int:
    seen: list[str] = []
    with holder._read_ctx() as conn:  # nested reads on this thread reuse this connection
        conn.set_trace_callback(seen.append)
        try:
            list_sessions_rich(holder, source="cli", limit=50)
        finally:
            conn.set_trace_callback(None)
    return len(seen)


@settings(max_examples=2, deadline=None, phases=_B_PHASES)
@given(first=_b_forests(max_chains=1), more=_b_forests(max_chains=3))
def test_b_list_statement_count_is_independent_of_chain_count(first, more) -> None:
    with _b_store() as store:
        holder = raw_holder(store)
        base = _BChain("p", 3, False, (), False, False, [1, 2, 3])
        _b_build_forest(holder, [base], [])
        alone = _b_list_statements(holder)
        extra = [_BChain(f"q{n}", 2 + n % 3, bool(n % 2), (), False, False, [10 * n + 10 + k for k in range(5)])
                 for n in range(len(more[0]) + 1)]
        _b_build_forest(holder, extra, [])
        assert _b_list_statements(holder) == alone


# ── B5-B7: chat routes, subagent chains, and readers on a store without created_source ───────────────────────


def _b_compress(holder, parent: str, child: str, source: str) -> None:
    publish_compression_child(holder, parent_session_id=parent, child_session_id=child, source=source,
                              system_prompt="p", messages=[{"role": "user", "content": "summary"}],
                              require_compression_lease=False)


def _b_set_active(holder, sid: str, at: float) -> None:
    _b_write(holder, "UPDATE sessions SET last_activity_at = ? WHERE id = ?", (at, sid))
    _b_write(holder, "UPDATE messages SET timestamp = ? WHERE session_id = ?", (at, sid))


_B_AGES = [5, 10, 15, 20, 25, 30, 35, 40]


@settings(max_examples=6, deadline=None, phases=_B_PHASES)
@example(segments=1, end_lone_chat=True, adopted=False, workers=[0], ages=_B_AGES)
@example(segments=2, end_lone_chat=False, adopted=False, workers=[0, 1], ages=_B_AGES)
@example(segments=1, end_lone_chat=False, adopted=True, workers=[0], ages=_B_AGES)
@example(segments=2, end_lone_chat=False, adopted=True, workers=[1], ages=_B_AGES)
@given(segments=st.integers(1, 3), end_lone_chat=st.booleans(), adopted=st.booleans(),
       workers=st.lists(st.integers(0, 3), max_size=3), ages=st.lists(st.integers(1, 50), min_size=8, max_size=8))
def test_b_chat_route_worker_rows_never_continue_match_or_promote(segments, end_lone_chat, adopted, workers,
                                                                   ages) -> None:
    now = time.time()
    with _b_store() as store:
        holder = raw_holder(store)
        seed_session(store, "chat", "telegram", **_B_ROUTE)
        chain = ["chat"]
        if adopted:  # the user resumed the chat onto a delegate row: that row is the chat's continuation
            seed_session(store, "adopted", "subagent", parent_session_id="chat", model_config={"_chat_adopted": True})
            store.sessions.end("chat", "compression")
            chain.append("adopted")
        for n in range(1, segments):
            _b_compress(holder, chain[-1], f"{chain[-1]}-c{n}", "telegram")
            chain.append(f"{chain[-1]}-c{n}")
        if len(chain) == 1 and end_lone_chat:
            store.sessions.end("chat", "compression")  # compressed with no continuation but its worker rows
        seed_session(store, "other", "telegram")
        names = []
        for n, at in enumerate(workers):  # markerless rows a subagent created, relabelled onto the chat's route
            parent = chain[min(at, len(chain) - 1)]
            seed_session(store, f"worker{n}", "subagent", parent_session_id=parent)
            store.routing.record_session_peer(f"worker{n}", source="telegram", **_B_ROUTE)
            store.sessions.set_title(f"worker{n}", f"side job {n}")
            names.append(f"worker{n}")
        # chain segments are older than "other", which is older than every worker row
        for i, sid in enumerate(chain):
            _b_set_active(holder, sid, now - 1000 - ages[i] - 100 * (len(chain) - i))
        _b_set_active(holder, "other", now - 500)
        for n, sid in enumerate(names):
            _b_set_active(holder, sid, now - ages[3 + n])

        for sid in chain:
            assert store.lineage.tip(sid) == chain[-1]

        def matches(**query) -> list[str]:
            return [row["id"] for row in list_sessions_rich(holder, order_by_last_active=True, **query)]

        assert matches(id_query=chain[-1]) == [chain[-1]]
        for n, sid in enumerate(names):
            assert matches(id_query=sid) == []
        if names:
            assert matches(search_query="side job") == []
        assert matches(limit=1) == ["other"]


@settings(max_examples=5, deadline=None, phases=_B_PHASES)
@example(segments=3, stamped={1}, null_root=False, reset=False)
@example(segments=2, stamped=set(), null_root=True, reset=False)
@example(segments=2, stamped=set(), null_root=False, reset=True)
@given(segments=st.integers(2, 4), stamped=st.sets(st.integers(1, 3)), null_root=st.booleans(),
       reset=st.booleans())
def test_b_subagent_chains_resolve_and_legacy_stamp_restores_created_source(segments, stamped, null_root,
                                                                             reset) -> None:
    with _b_store() as store:
        holder = raw_holder(store)
        seed_session(store, "worker", "subagent")
        if reset:  # a local /new of the subagent row: a reset child carrying only _reset_from
            holder._execute_write(lambda conn: _publish_child_session_row(
                holder, conn, conn.execute("SELECT * FROM sessions WHERE id = 'worker'").fetchone(),
                parent_session_id="worker", child_session_id="reset", source="cli", model="m",
                model_config={"_reset_from": "worker"}, system_prompt=None, cwd=None, profile_name=None))
            _b_compress(holder, "reset", "reset-c1", "cli")
        chain = ["worker"]
        for n in range(1, segments):
            _b_compress(holder, chain[-1], f"worker-c{n}", "subagent")
            chain.append(f"worker-c{n}")
            if n in stamped:  # the peer stamp relabels a worker segment onto a chat's route
                store.routing.record_session_peer(chain[-1], source="telegram", **_B_ROUTE)
        if null_root:  # a parent written before created_source existed
            _b_write(holder, "UPDATE sessions SET created_source = NULL WHERE id = 'worker'")
        for sid in chain:
            assert store.lineage.tip(sid) == chain[-1]
        assert store.lineage.lineage(chain[-1]) == tuple(chain)
        if reset:
            assert store.lineage.tip("reset") == "reset-c1"
            assert store.lineage.tip("worker") == chain[-1]
        assert stamp_legacy_compression_chains(holder) == int(null_root)
        assert get_session(holder, "worker")["created_source"] == "subagent"
        assert store.lineage.tip("worker") == chain[-1]


@settings(max_examples=3, deadline=None, phases=_B_PHASES)
@given(segments=st.integers(2, 5))
def test_b_reader_without_created_source_follows_chain_and_learns_once(segments) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        chain = ["chat"] + [f"chat-c{n}" for n in range(1, segments)]
        with open_persistence(profile_scope(home=home)) as writer:
            seed_session(writer, "chat", "telegram", **_B_ROUTE)
            for parent, child in itertools.pairwise(chain):
                _b_compress(raw_holder(writer), parent, child, "telegram")
            raw_holder(writer)._execute_write(lambda conn: (
                conn.execute("DROP INDEX IF EXISTS idx_sessions_local_created_started"),
                conn.execute("ALTER TABLE sessions DROP COLUMN created_source")))
        with open_persistence_reader(home / "state.db") as reader:
            holder = raw_holder(reader)
            prepares = [0]

            def count(*_args) -> int:
                prepares[0] += 1
                return sqlite3.SQLITE_OK

            with holder._read_ctx() as conn:  # a read-only handle reads on its one connection
                conn.set_authorizer(count)
            assert reader.lineage.tip(chain[0]) == chain[-1]  # warm the statement cache
            # A failed statement is compiled again on every attempt; the fallback, once learned, is cached. So the
            # compile work of a walk is the same wherever in the chain it starts.
            costs = []
            for sid in chain:
                prepares[0] = 0
                assert reader.lineage.tip(sid) == chain[-1]
                costs.append(prepares[0])
            assert len(set(costs)) == 1, costs
            rows = list_sessions_rich(holder, order_by_last_active=True, id_query=chain[-1])
            assert [row["id"] for row in rows] == [chain[-1]]
