"""Child-aware adapter that runs spec 034's concurrency suite through the real sqlite-v2 ``PersistenceStore``.

Spec 034's ``run_conc_suite.py`` drives ``harness.py run`` once per arm and repeat; each run spawns one OS process per
role (gateway, cli, cron, subagent, desktop, searcher, jobs, sampler) through ``harness.py child``. Point the suite's
``--harness`` at this file and every run, and every child it spawns, comes through here instead:

    BENCH_CORE_DIR=<034 scripts/core> BENCH_V2_DIR=<sqlite-v2 store dir> S032=<032 scripts/battery> \\
    python run_conc_suite.py --harness tests/persistence_sqlite_v2/bench_adapter.py \\
        --new <034 prototype store dir> --today <normalized legacy state.db> --out OUT ...

The suite's two arms keep their labels, so its pairing and aggregation run unchanged; what each arm drives:

- ``legacy``: the baseline, spec 034's prototype ``core.NewStore`` over ``--new`` (the store ``prep.py`` built);
- ``new``: ``persistence.sqlite_v2`` opened through ``SQLiteV2Backend`` over ``BENCH_V2_DIR`` (the store
  ``hermes sessions migrate-store`` wrote), every harness verb mapped onto the repository call the product makes at
  that step (``CALLSEQ.md``). Both arms run the harness's new-design run path (clone of three files, ids as stored, a
  jobs process): the sqlite-v2 jobs process runs the product's ``JobRunner``, and every other sqlite-v2 child starts
  with ``HERMES_SQLITE_V2_JOB_RUNNER=0`` so exactly one process does the off-path work, as in the baseline.

Both arms replay the same targets: the sqlite-v2 run picks them from ``--new`` (the baseline's store) and refuses to
start when one of them is missing from ``BENCH_V2_DIR``.

``BENCH_BASELINE=sqlite`` makes the ``legacy`` arm the real Python legacy provider instead of the prototype:
``persistence.sqlite`` opened through ``SQLiteBackend`` over the harness's legacy run path (its clone of ``--today``,
compression tips as targets, no jobs process: legacy search indexes inline), every verb the same repository call as
on sqlite-v2. The default (``core``) keeps the raw ``core.NewStore`` reference.

Wall runs and statement runs are separate: children attach no statement observer and no counting connection unless
``BENCH_INSTRUMENT=1``, so a run's latencies are measured with zero observers (sqlite-v2's holder skips its observer
path when none is attached). ``stmts`` reads only instrumented runs and flags a child that was not.

Every child writes ``bench-<name>.json`` next to the harness's own outputs: the provider (``core`` or ``sqlite-v2``),
the class and module of the store it opened, the product checkout and commit it ran from, and the top-level SQL
statements each harness op ran (``test_stmt_budgets.py`` counting: ``execute``/``executemany`` calls, one each, minus
transaction control and PRAGMAs; sqlite-v2 through the holder's statement observer, the baseline at its connections).
A child whose store is not its arm's provider exits non-zero before it signals ready, so the run is invalid.
``bench_adapter.py stmts OUT_ROOT`` checks every run's children and compares statements per op and per gateway turn
between the arms; every other command goes to ``harness.py`` unchanged.

The ``test_*`` functions at the bottom prove the adapter (``pytest tests/persistence_sqlite_v2/bench_adapter.py``); the
harness-driven ones need copies of spec 034's scripts and spec 032's battery named by ``BENCH_CORE_DIR`` and ``S032``
(outside the Hermes home: the suite's home-I/O guard refuses reads there) and skip, saying so, without them.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROVIDER_ENV = "BENCH_PROVIDER"              # set on every child this adapter spawns: core | core-legacy | sqlite | sqlite-v2
V2_DIR_ENV = "BENCH_V2_DIR"
SHA_ENV = "BENCH_PRODUCT_SHA"
RUNNER_ENV = "HERMES_SQLITE_V2_JOB_RUNNER"
BASELINE_ENV = "BENCH_BASELINE"              # the legacy arm's provider: core (default) | core-legacy | sqlite
INSTRUMENT_ENV = "BENCH_INSTRUMENT"          # 1: count statements (a stmts run); otherwise a zero-observer wall run
CORE, CORE_LEGACY, SQLITE, V2 = "core", "core-legacy", "sqlite", "sqlite-v2"
ARM_PROVIDER = {"legacy": CORE, "new": V2}


def arm_provider(arm: str) -> str:
    """The provider an arm runs: ``new`` is sqlite-v2; ``legacy`` is the v2 prototype (``core``), the aligned
    fetch-only legacy prototype (``core-legacy``), or the real legacy Python provider (``sqlite``)."""
    if arm == "legacy":
        bl = os.environ.get(BASELINE_ENV, CORE)
        if bl not in (CORE, CORE_LEGACY, SQLITE):
            raise SystemExit(f"FATAL: {BASELINE_ENV} must be one of {CORE!r}, {CORE_LEGACY!r}, {SQLITE!r} (got {bl!r})")
        return bl
    return ARM_PROVIDER[arm]


def instrumented() -> bool:
    return os.environ.get(INSTRUMENT_ENV) == "1"
PREVIEW_CHARS = 2048                         # the desktop's transcript page (apps/desktop: tool_preview_chars=2048)
LEASE_TTL_S = 300.0
ROUTE_PREFIX = "agent:main:telegram:dm:"     # ops.gateway_turn's route key, + the session id


def core_dir() -> Path:
    d = os.environ.get("BENCH_CORE_DIR")
    if not d:
        raise SystemExit("BENCH_CORE_DIR must name spec 034's scripts/core (and S032 spec 032's scripts/battery)")
    return Path(d)


def load_harness() -> types.ModuleType:
    """Spec 034's ``harness`` module (which imports its ``core``, ``ops`` and ``stores``)."""
    d = str(core_dir())
    if d not in sys.path:
        sys.path.insert(1, d)
    import harness
    return harness


def product_sha() -> str:
    """The commit of the checkout this file runs from, ``+dirty`` when tracked files differ from it."""
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=False).stdout.strip()
    return (sha or "unknown") + ("+dirty" if dirty else "")


# ------------------------------------------------------------------ statement counting, per harness op


class StatementCounter:
    """Counted statements attributed to the harness op running on the calling thread (``ops.Rec.op``)."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self.ops: dict[str, list[int]] = {}          # op -> [calls, statements]
        self.unattributed = 0

    def bump(self, sql: str) -> None:
        from tests.persistence_sqlite_v2.statement_counting import is_counted

        if not is_counted(sql):
            return
        if getattr(self._local, "n", None) is None:
            with self._lock:
                self.unattributed += 1
        else:
            self._local.n += 1

    def wrap(self, rec_cls: type) -> None:
        """Attribute every statement run inside ``rec_cls.op`` to that op's name."""
        inner = rec_cls.op
        counter = self

        def op(rec: Any, name: str, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
            counter._local.n = 0
            try:
                return inner(rec, name, fn, *a, **kw)
            finally:
                n, counter._local.n = counter._local.n, None
                with counter._lock:
                    row = counter.ops.setdefault(name, [0, 0])
                    row[0] += 1
                    row[1] += n
        rec_cls.op = op

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {"ops": {k: {"calls": c, "statements": s} for k, (c, s) in sorted(self.ops.items())},
                    "unattributed": self.unattributed}


def counting_connections(counter: StatementCounter) -> None:
    """The baseline's statements: every connection ``sqlite3.connect`` opens in this process counts its
    ``execute``/``executemany`` calls (the prototype binds its statement helper ``Q`` under several names, so the
    connection is the one place all of them pass). A caller's own ``factory`` is kept and subclassed: the real legacy
    provider opens through ``hermes_cli.sqlite_safe_read.connect_tracked``, which always passes its fd-tracking
    factory, so replacing only an absent factory would count nothing on that arm."""
    counting: dict[type, type] = {}

    def counting_factory(base: type) -> type:
        if base not in counting:
            class Counting(base):  # type: ignore[misc, valid-type]
                def execute(self, sql: str, *a: Any) -> sqlite3.Cursor:  # type: ignore[override]
                    counter.bump(sql)
                    return super().execute(sql, *a)

                def executemany(self, sql: str, *a: Any) -> sqlite3.Cursor:  # type: ignore[override]
                    counter.bump(sql)
                    return super().executemany(sql, *a)
            counting[base] = Counting
        return counting[base]

    connect = sqlite3.connect

    def counted_connect(*a: Any, **kw: Any) -> sqlite3.Connection:
        kw["factory"] = counting_factory(kw.get("factory") or sqlite3.Connection)
        return connect(*a, **kw)
    sqlite3.connect = counted_connect


# ------------------------------------------------------------------ the sqlite-v2 store behind the harness verbs


class V2Store:
    """The harness's store verbs (``core.NewStore``'s names and returns) over a ``PersistenceStore``: each verb is the
    repository call the product makes at that step of a turn (``CALLSEQ.md`` step numbers). ``provider`` picks the
    backend: sqlite-v2 (default) or the real legacy Python provider (``sqlite``), both behind the same protocols."""

    def __init__(self, d: str | Path, *, role: Optional[str] = None, name: str = "bench", create: bool = False,
                 provider: str = V2) -> None:
        import persistence_assembly

        if provider == SQLITE:
            from persistence.sqlite import SQLiteBackend as Backend      # the public name loads every repository
        else:
            from persistence.sqlite_v2._backend import SQLiteV2Backend as Backend

        self.d, self.provider = Path(d), provider
        if not create and not (self.d / "state.db").exists():
            raise SystemExit(f"FATAL: no {provider} store at {self.d} (a benchmark never creates one)")
        scope = persistence_assembly.profile_scope(home=self.d)
        self.backend = Backend({scope.hermes_home_key: self.d / "state.db"})
        self.store: Any = self.backend.open(scope)
        self.store.ready()
        self.epoch: Optional[int] = None
        if role == "gateway":                        # the gateway takes the authority epoch once, at boot
            self.epoch = self.store.runtime.begin_epoch(instance_id=f"bench-{name}-{os.getpid()}")

    def close(self) -> None:
        self.backend.close()

    def holder(self) -> Any:
        return self.store.holder()

    def _epoch(self) -> int:
        if self.epoch is None:
            self.epoch = self.store.runtime.begin_epoch(instance_id=f"bench-{os.getpid()}")
        return self.epoch

    # ---------------- turn-path reads
    def tip(self, sid: str) -> Any:                                             # 1, 10, 12
        return self.store.lineage.tip(sid)

    def get_core(self, sid: str) -> Any:                                        # 2, 4, 15, 17, 36
        return self.store.sessions.get(sid)

    def head(self, sid: str) -> int:                                            # 39 reads message_count
        """The cached-agent guard's hot read of the session this turn wrote: ``append`` follows a closed compression
        root to its D5 continuation tip, so the guard reads the tip's count, never the closed root's frozen one."""
        target = self.__dict__.get("_append_tips", {}).get(sid, sid)
        row = self.store.sessions.get(target)
        return int(row.message_count) if row is not None else 0

    def prompt_epoch(self, sid: str) -> int:                                    # 18
        return self.store.sessions.prompt_refresh_epoch(sid)

    # ---------------- routing
    def route(self, key: str, entry: dict[str, Any], sid: str) -> None:        # 3, 10, 11, 38, 40
        self.store.routing.upsert_routing_entry(key, json.dumps(entry))

    def record_peer(self, sid: str, user_id: str, chat_id: str, name: str) -> Any:   # 38
        """The peer stamp under the route key ``ops.gateway_turn`` upserts (an unkeyed stamp is the product's no-op)."""
        return self.store.routing.record_session_peer(sid, source="telegram", session_key=ROUTE_PREFIX + sid,
                                                      user_id=user_id, chat_id=chat_id, chat_type="dm",
                                                      display_name=name)

    # ---------------- admissions
    def adm_find(self, principal: str, sid: str, rid: str) -> Any:            # 5
        return self.store.admissions.find(principal_id=principal, session_id=sid, request_id=rid)

    def admit(self, sid: str, principal: str, rid: str, text: str) -> str:    # 6
        record, _ = self.store.admissions.admit(epoch=self._epoch(), principal_id=principal, session_id=sid,
                                                request_id=rid, payload={"input": text})
        return record.admission_id

    def adm_list(self, sid: str) -> Any:                                        # 7, 44
        return self.store.admissions.list(session_id=sid)

    def adm_get(self, tid: str) -> Any:                                         # 8, 43
        return self.store.admissions.get(admission_id=tid)

    def claim(self, sid: str) -> Optional[tuple[str, int, int, int]]:          # 9, 44
        claimed = self.store.admissions.claim(epoch=self._epoch(), session_id=sid)
        if not claimed:
            return None
        return claimed.admission_id, self._epoch(), claimed.generation, claimed.transcript_mark

    def settled_result(self, tid: str, sid: Optional[str] = None) -> Any:      # 41
        return self.store.admissions.settled_result(admission_id=tid)

    def settle(self, sid: str, tid: str, ep: int, gen: int, result: str) -> Any:   # 42
        from persistence.authority.admissions import AdmissionOutcome

        return self.store.admissions.settle(epoch=ep, admission_id=tid, generation=gen,
                                            outcome=AdmissionOutcome.COMPLETED, result=json.loads(result))

    def receipt(self, sid: str) -> Any:                                         # 44 (the idle-ACP check)
        from persistence import AuthorityRefusal

        try:
            return self.store.bindings.receipt(sid)
        except AuthorityRefusal:
            return None                              # a messaging session holds no binding

    # ---------------- turn lease, activity
    def lease_acquire(self, sid: str, holder: str, ttl: float = LEASE_TTL_S) -> bool:   # 13
        return self.store.coordination.try_acquire_turn_lease(session_id=sid, holder=holder, ttl_seconds=ttl)

    def lease_expires(self, sid: str, holder: str) -> Optional[float]:         # 14
        return self.store.coordination.turn_lease_expires_at(session_id=sid, holder=holder)

    def lease_release(self, sid: str, holder: str) -> None:                    # 34
        self.store.coordination.release_turn_lease(session_id=sid, holder=holder)

    def touch(self, sid: str, label: str) -> None:                             # 16
        from persistence.core.errors import StoreContention

        try:
            self.store.sessions.touch_activity(sid, description=label)
        except StoreContention:
            return                                   # the activity stamp gives up at its patience, as the agent's does

    def clear_labels(self, sid: str) -> None:                                  # 35
        self.store.sessions.clear_activity_labels(sid)

    # ---------------- transcript writes and usage
    def append(self, sid: str, turn_id: Any, role: str, content: str, *, holder: Optional[str] = None,
               tool_calls: Optional[list[dict[str, Any]]] = None, tool_call_id: Optional[str] = None,
               tool_name: Optional[str] = None, reasoning: Optional[str] = None,
               st: Any = None) -> tuple[int, None]:                                        # 22, 26, 28, 31
        """``st`` (the prototype's write stats, which the harness's append wrapper always passes) is not recorded."""
        from persistence import CompressionClosed
        from persistence.conversation.messages import NewMessage

        row = NewMessage(role, content, tool_calls=tuple(tool_calls or ()), tool_call_id=tool_call_id,
                         tool_name=tool_name, reasoning=reasoning)
        tips = self.__dict__.setdefault("_append_tips", {})
        target = tips.get(sid, sid)
        try:
            result = self.store.messages.append_batch(target, [row], turn_lease_holder=holder)
        except CompressionClosed:
            # Under D5, legacy compression chains stay separate continuation sessions rather than folded aliases;
            # resolve the open tip once per session and append under the same shared conversation turn lease.
            target = str(self.store.lineage.tip(sid))
            tips[sid] = target
            result = self.store.messages.append_batch(target, [row], turn_lease_holder=holder)
        return int(result.outcomes[0].id), None      # the entry's id is its search docid

    def usage_queue(self, sid: str, turn_id: Any, k: int, model: str = "m") -> None:   # 25, 30
        from persistence.conversation.usage import TokenCounts, UsageDelta

        tokens = TokenCounts(input_tokens=1200 + k % 997, output_tokens=150 + k % 89, cache_read_tokens=600)
        self.store.usage.queue_usage(sid, UsageDelta(tokens=tokens, api_call_count=1, estimated_cost_usd=0.002))

    def usage_flush(self, sid: str) -> None:                                    # 23, 33
        self.store.usage.flush_usage()

    # ---------------- sessions
    def create_session(self, sid: str, via: str, principal: Any = None, parent: Optional[str] = None,
                       link_kind: Optional[str] = None, prefix_sha: Any = None) -> Any:
        from persistence.conversation.sessions import NewSession, SessionLineageKind

        kind = SessionLineageKind.DELEGATE if parent else SessionLineageKind.NONE
        return self.store.sessions.create(NewSession(sid, via, parent_session_id=parent, lineage_kind=kind))

    def end_session(self, sid: str, reason: str = "completed") -> None:
        self.store.sessions.end(sid, reason)

    # ---------------- desktop and search reads
    def read_conversation(self, sid: str, model: bool = True) -> int:          # 12 (model) / the desktop's open
        from persistence.conversation.messages import ConversationRequest, TranscriptView

        request = (ConversationRequest(repair_alternation=True) if model
                   else ConversationRequest(view=TranscriptView.DISPLAY))
        return len(self.store.messages.read_conversation(sid, request))

    def page(self, sid: str, before_seq: int, limit: int = 50) -> Any:
        from persistence.conversation.messages import TranscriptRead, TranscriptView

        return self.store.messages.read_transcript_page(
            sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=limit, latest=True, tool_preview_chars=PREVIEW_CHARS))

    def get_full(self, sid: str) -> Any:
        """``sessions.get`` with its exact counts and totals read (the lazy totals compute on first access)."""
        row = self.store.sessions.get(sid)
        if row is not None:
            _ = (row.message_count, row.tool_call_count, row.input_tokens, row.estimated_cost_usd)
        return row

    def list_sessions(self, limit: int = 50, offset: int = 0, min_count: int = 1) -> Any:
        """The baseline's sidebar: most recently active first, sessions holding at least ``min_count`` messages."""
        from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow

        query = SessionQuery(order=SessionOrder.LAST_ACTIVE, min_message_count=min_count)
        return self.store.sessions.list_sessions(query, SessionWindow(limit=limit, offset=offset), include_preview=True)

    def search(self, term: str, limit: int = 20) -> Any:
        return self.store.search.search_messages(term, limit=limit)


def assert_legacy_py(store: Any) -> None:
    """The handle a real-legacy child opened is ``persistence.sqlite`` (never sqlite-v2, never the prototype)."""
    module = type(store.store).__module__
    if not module.startswith("persistence.sqlite.") or module.startswith("persistence.sqlite_v2."):
        raise SystemExit(f"FATAL: the real-legacy arm opened {module}.{type(store.store).__name__}")


def assert_v2(store: Any) -> None:
    """The handle a sqlite-v2 child opened is the real provider (never the prototype)."""
    module = type(store.store).__module__
    if not module.startswith("persistence.sqlite_v2."):
        raise SystemExit(f"FATAL: the sqlite-v2 arm opened {module}.{type(store.store).__name__}")
    with store.holder().read() as conn:
        app_id = conn.execute("PRAGMA application_id").fetchone()[0]
    if app_id != 1213420593:                         # 'HST1'
        raise SystemExit(f"FATAL: {store.d / 'state.db'} has application_id {app_id}, not sqlite-v2's state.db")


# ------------------------------------------------------------------ the sqlite-v2 jobs process


def job_pass(runner: Any, failures: list[Any], rel: Callable[[], float]) -> dict[str, Any]:
    """One ``JobRunner`` pass. The runner logs a failing job and retries it at its next turn, so a job that failed in
    this pass is recorded in ``failures`` and fails the op (the run's error count sees it)."""
    due = dict(runner._due)
    out = runner.tick()
    failed = {k: v for k, v in runner.errors.items() if runner._due.get(k) != due.get(k)}   # the jobs that ran
    if failed:
        failures.append([rel(), failed])
        raise RuntimeError(f"sqlite-v2 jobs failed: {sorted(failed)}")
    return out


def v2_jobs(h: Any, cfg: dict[str, Any]) -> None:
    """The jobs role on sqlite-v2: the product's ``JobRunner`` ticking at its own cadence on its own holder, until the
    writers are done and the feeder reached the head with the purge queue drained (or the run's cap). Records the
    harness's ``feed`` progress rows (time, cursor, entries fed) so turns-until-searchable is measured as on the
    baseline; the cursor and head probes read through a raw read-only connection, outside every counted op."""
    from persistence.sqlite_v2.projections import runner as runner_mod
    from persistence.sqlite_v2.projections import search_purge

    ops = sys.modules["ops"]
    R = ops.Rec(cfg["name"])
    S = h.open_store(cfg)
    holder = S.holder()
    runner = runner_mod.JobRunner(holder, owner=f"bench-jobs-{os.getpid()}")
    probe = sqlite3.connect(f"file:{Path(cfg['dir']) / 'state.db'}?mode=ro", uri=True, isolation_level=None)
    probe.execute(f"ATTACH DATABASE 'file:{Path(cfg['dir']) / 'projections.db'}?mode=ro' AS pj")
    extra: dict[str, Any] = {"turns": [], "feed": [], "fold": [], "ckpt": [], "wal": [], "reads": [], "sys": [],
                             "rate_lag": [], "pace": []}
    end = h.wait_start(cfg)
    R.t0 = cfg["start_at"]
    flag = Path(cfg["done_flag"])

    def rel() -> float:
        return round(time.time() - cfg["start_at"], 4)

    def stopping() -> bool:
        return flag.exists() or time.time() >= end

    failures: list[Any] = extra.setdefault("runner_errors", [])
    ru0 = h.rusage()
    while True:
        now = time.time()
        if now >= end + 30 or (flag.exists() and now >= flag.stat().st_mtime + 30):
            break
        out = R.op("job.tick", job_pass, runner, failures, rel) or {}
        cur = probe.execute("SELECT indexed_through_msg FROM pj.search_state WHERE singleton = 1").fetchone()[0]
        extra["feed"].append([rel(), cur, out.get("search_feed") or 0])
        if (out.get("rollup") or {}).get("folded") is not None:
            extra["fold"].append([rel(), out["rollup"]["folded"]])
        if stopping():
            top = probe.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0]
            if cur >= top and search_purge.pending(holder) == 0:
                extra["drained_at"] = rel()
                break
        time.sleep(runner_mod.TICK_S)
    runner.stop()
    ru1 = h.rusage()
    res = {"name": cfg["name"], "role": "jobs", "rows": R.rows, "extra": extra,
           "rusage": ({k: round(ru1[k] - ru0[k], 4) for k in ru1 if k != "maxrss"} | {"maxrss": ru1["maxrss"]})
           if ru0 and ru1 else None, "runq_s": None, "content_stats": None}
    (Path(cfg["out"]) / f"proc-{cfg['name']}.json").write_text(json.dumps(res))
    probe.close()
    S.close()


# ------------------------------------------------------------------ child and run entry points


def _make_raw_legacy_store(core_mod: Any) -> type:
    """Fetch-only subclass of spec 034's ``core.LegacyStore``: issues the exact 034/032 SQL statements unchanged
    without ``workload.py``'s per-row ``dict(zip(...))`` and Python display-dedupe passes so both raw arms
    (``core`` and ``core-legacy``) fetch rows and build nothing."""
    W = core_mod.W

    class RawLegacyStore(core_mod.LegacyStore):  # type: ignore[misc, valid-type]
        def read_conversation(self, sid: str, model: bool = True) -> tuple[int, int]:
            c = self.rd
            ids = W.today_lineage(c, sid)
            ph = ",".join("?" * len(ids))
            c.execute("BEGIN")
            try:
                rows = c.execute(
                    f"SELECT {W._ROW_COLS} FROM messages WHERE session_id IN ({ph}) AND (active = 1 OR compacted = 1) ORDER BY id",
                    ids,
                ).fetchall()
                removed = c.execute(
                    f"SELECT session_id, id, role, timestamp, tool_call_id, tool_calls, tool_name, display_kind, display_metadata, "
                    f"message_uid, absorbed_message_uids, display_identity, active, compacted, CASE WHEN display_identity IS NULL "
                    f"THEN content END AS content FROM messages WHERE session_id IN ({ph}) AND active = 0 AND compacted = 0 ORDER BY id",
                    ids,
                ).fetchall()
            finally:
                c.execute("ROLLBACK")
            return len(rows), len(removed)

        def list_sessions(self, limit: int = 50, offset: int = 0, min_count: int = 1) -> tuple[list[Any], int]:
            c = self.rd
            cur = c.execute(W.T_LIST_SQL, (limit, offset))
            cols = [d[0] for d in cur.description]
            id_i, er_i = cols.index("id"), cols.index("end_reason")
            rows = cur.fetchall()
            tip_sql = f"SELECT s.message_count, s.title, {W.T_PREVIEW} FROM sessions s WHERE s.id = ?"
            for r in rows:
                if r[er_i] == "compression":
                    tip = W.today_tip(c, r[id_i])
                    if tip != r[id_i]:
                        c.execute(tip_sql, (tip,)).fetchone()
            return rows, 0

        def close(self) -> None:
            rd = getattr(self.local, "rd", None)
            if rd is not None:
                rd.close()
                self.local.rd = None
            if self.st is not None:
                self.st.close()
                self.st = None

    return RawLegacyStore


def child(path: str) -> None:
    """One harness child, run as its arm's provider, with its statements counted per op and its identity recorded."""
    provider = os.environ.get(PROVIDER_ENV)
    if provider not in (CORE, CORE_LEGACY, SQLITE, V2):
        raise SystemExit(f"FATAL: {PROVIDER_ENV} is {provider!r}; children are spawned by bench_adapter.py run")
    cfg = json.loads(Path(path).read_text())
    h = load_harness()
    ops = sys.modules["ops"]
    counter = StatementCounter()
    counter.wrap(ops.Rec)
    ident: dict[str, Any] = {"name": cfg["name"], "role": cfg["role"], "provider": provider, "pid": os.getpid(),
                             "product_sha": os.environ.get(SHA_ENV), "product_root": str(REPO),
                             "instrumented": instrumented()}
    opened: list[Any] = []
    if provider == SQLITE:
        import persistence.sqlite as legacy_pkg

        ident["sqlite_package"] = str(Path(legacy_pkg.__file__).parent)
        if instrumented():
            counting_connections(counter)

        def open_legacy(c: dict[str, Any], job: bool = False) -> V2Store:
            S = V2Store(c["dir"], role=c.get("role"), name=c.get("name", "bench"), provider=SQLITE)
            assert_legacy_py(S)
            opened.append(S)
            return S
        h.open_store = open_legacy
        h.check_stack = lambda S, c: True
        h.last_doc = lambda S, mid: mid or None
    elif provider == V2:
        import persistence.sqlite_v2 as v2pkg
        os.environ[RUNNER_ENV] = "0"                 # one jobs process does the off-path work, as on the baseline
        ident["sqlite_v2_package"] = str(Path(v2pkg.__file__).parent)
        if instrumented():
            from tests.persistence_sqlite_v2 import statement_counting

            statement_counting.install()
            statement_counting.add_statement_observer(lambda _holder_, sql, _many: counter.bump(sql))

        def open_store(c: dict[str, Any], job: bool = False) -> V2Store:
            S = V2Store(c["dir"], role=c.get("role"), name=c.get("name", "bench"))
            assert_v2(S)
            opened.append(S)
            return S
        h.open_store = open_store
        h.check_stack = lambda S, c: True            # the prototype's P1Config check has no sqlite-v2 counterpart
        h.last_doc = lambda S, mid: mid or None
    elif provider == CORE_LEGACY:
        if instrumented():
            counting_connections(counter)
        core = sys.modules["core"]
        raw_cls = _make_raw_legacy_store(core)

        def open_core_legacy(c: dict[str, Any], job: bool = False) -> Any:
            S = raw_cls(Path(c["dir"]) / "state.db", agent=c.get("role") in h.AGENT_ROLES)
            if not isinstance(S, core.BaseLegacyStore):
                raise SystemExit(f"FATAL: the core-legacy arm opened {type(S).__module__}.{type(S).__name__}")
            opened.append(S)
            return S
        h.open_store = open_core_legacy
    else:
        if instrumented():
            counting_connections(counter)
        core = sys.modules["core"]

        def open_core(c: dict[str, Any], job: bool = False, _inner: Callable[..., Any] = h.open_store) -> Any:
            S = _inner(c, job)
            if not isinstance(S, core.BaseNewStore):
                raise SystemExit(f"FATAL: the baseline arm opened {type(S).__module__}.{type(S).__name__}")
            opened.append(S)
            return S
        h.open_store = open_core
    try:
        if cfg["role"] == "sampler":                # the harness opens no store for it: open, check and close one here
            h.configure(cfg)
            S = h.open_store(cfg)
            S.close()
        if provider == V2 and cfg["role"] == "jobs":
            v2_jobs(h, cfg)
        else:
            h.child(path)
    finally:
        if opened:
            S = opened[-1]
            inner = getattr(S, "store", S)
            ident.update(store_class=f"{type(inner).__module__}.{type(inner).__name__}")
        ident["statements"] = counter.report() if instrumented() else None
        (Path(cfg["out"]) / f"bench-{cfg['name']}.json").write_text(json.dumps(ident, indent=1))


class _Spawner(types.ModuleType):
    """``harness.subprocess`` for one run: its child processes are this file's ``child``, tagged with the provider."""

    def __init__(self, provider: str, sha: str) -> None:
        super().__init__("subprocess")
        self._provider, self._sha = provider, sha

    def __getattr__(self, name: str) -> Any:
        return getattr(subprocess, name)

    def Popen(self, args: list[str], *a: Any, **kw: Any) -> subprocess.Popen:
        if len(args) >= 4 and str(args[2]).endswith("harness.py") and args[3] == "child":
            args = [sys.executable, "-B", str(Path(__file__).resolve()), "child", *args[4:]]
            kw["env"] = {**os.environ, **kw.get("env", {}), PROVIDER_ENV: self._provider, SHA_ENV: self._sha}
        return subprocess.Popen(args, *a, **kw)


def run_parser(h: Any) -> Any:
    """``harness.py run``'s arguments (its ``__main__`` block builds them inline)."""
    import argparse

    ap = argparse.ArgumentParser(prog="bench_adapter.py run")
    ap.add_argument("cmd")
    ap.add_argument("--arm", required=True, choices=["new", "legacy"])
    ap.add_argument("--new", required=True)
    ap.add_argument("--today", required=True)
    ap.add_argument("--scenario", required=True, choices=list(h.SCENARIOS))
    ap.add_argument("--mode", required=True, choices=["real", "stress", "rate"])
    ap.add_argument("--dur", type=int, default=60)
    ap.add_argument("--max-wall", type=int, default=int(os.environ.get("CORE_MAX_WALL", "1800")))
    ap.add_argument("--fold-every", type=float, default=15.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real-content", action="store_true")
    ap.add_argument("--content-pack")
    ap.add_argument("--quota-profile", default="legacy", choices=list(h.QUOTA_PROFILES))
    ap.add_argument("--quota-json")
    ap.add_argument("--rate-targets")
    ap.add_argument("--rate-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--keep-work", action="store_true")
    h.add_stack_args(ap)
    return ap


def run(argv: list[str]) -> None:
    """``harness.py run`` for one arm: the ``legacy`` label runs the baseline, ``new`` runs sqlite-v2 (module doc)."""
    i = argv.index("--arm")
    label = argv[i + 1]
    provider = arm_provider(label)
    out = Path(argv[argv.index("--out") + 1])
    base_dir = argv[argv.index("--new") + 1]
    fresh = not out.exists()                         # the harness refuses an existing OUT: leave its meta alone
    argv = list(argv)
    if provider not in (SQLITE, CORE_LEGACY):
        argv[i + 1] = "new"                          # the v2 prototype and sqlite-v2 take the new-design run path
    sha = product_sha()
    h = load_harness()
    h.subprocess = _Spawner(provider, sha)
    if provider == V2:
        v2_dir = os.environ.get(V2_DIR_ENV)
        if not v2_dir or not (Path(v2_dir) / "state.db").exists():
            raise SystemExit(f"{V2_DIR_ENV} must name a sqlite-v2 store dir (got {v2_dir!r})")
        argv[argv.index("--new") + 1] = v2_dir
        os.environ[RUNNER_ENV] = "0"                 # the run's own preflight store starts no runner
        pick = h.stores.pick_targets

        def same_targets(new_dir: str, today_db: str, **kw: Any) -> dict[str, Any]:
            targets = pick(base_dir, today_db, **kw)
            ids = {s for group in ("long", "medium", "ended", "spare") for s, _ in targets[group]}
            have = sqlite3.connect(f"file:{Path(v2_dir) / 'state.db'}?mode=ro", uri=True)
            try:
                missing = [s for s in sorted(ids) if have.execute("SELECT 1 FROM sessions WHERE id = ?", (s,)).fetchone() is None]
            finally:
                have.close()
            if missing:
                raise SystemExit(f"FATAL: {len(missing)} baseline targets absent from the sqlite-v2 store: {missing[:5]}")
            return targets
        h.stores.pick_targets = same_targets

        def open_store(c: dict[str, Any], job: bool = False) -> V2Store:
            S = V2Store(c["dir"], role=c.get("role"), name="preflight")
            assert_v2(S)
            return S
        h.open_store = open_store
        h.check_stack = lambda S, c: True
    elif provider == SQLITE:                         # the legacy run path: the harness clones --today's state.db
        def open_legacy(c: dict[str, Any], job: bool = False) -> V2Store:
            S = V2Store(c["dir"], role=c.get("role"), name="preflight", provider=SQLITE)
            assert_legacy_py(S)
            return S
        h.open_store = open_legacy
        h.check_stack = lambda S, c: True
    elif provider == CORE_LEGACY:                    # the legacy run path with fetch-only core.LegacyStore
        core = sys.modules["core"]
        raw_cls = _make_raw_legacy_store(core)

        def open_core_legacy_pre(c: dict[str, Any], job: bool = False) -> Any:
            return raw_cls(Path(c["dir"]) / "state.db", agent=c.get("role") in h.AGENT_ROLES)
        h.open_store = open_core_legacy_pre
    try:
        h.run(run_parser(h).parse_args(argv))
    finally:
        meta = out / "meta.json"
        if fresh and meta.exists():
            m = json.loads(meta.read_text())
            m.update(arm=label, provider=provider, product_sha=sha, instrumented=instrumented(),
                     store_dir=(os.environ.get(V2_DIR_ENV) if provider == V2
                                else argv[argv.index("--today") + 1] if provider in (SQLITE, CORE_LEGACY) else base_dir))
            meta.write_text(json.dumps(m, indent=1))


# ------------------------------------------------------------------ statement comparison over a suite


def stmts(root: Path) -> dict[str, Any]:
    """Every run under ``root``: each child ran its arm's provider and recorded its statements; then statements per op
    call and per gateway turn by arm, and the ratio sqlite-v2 / baseline."""
    problems: list[str] = []
    per_arm: dict[str, dict[str, list[int]]] = {"legacy": {}, "new": {}}
    turns: dict[str, list[int]] = {"legacy": [0, 0], "new": [0, 0]}     # [gateway turns, statements in them]
    shas: dict[str, set[str]] = {"legacy": set(), "new": set()}
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.loads((run_dir / "meta.json").read_text())
        arm = meta.get("arm")
        if arm not in per_arm:
            continue
        cfgs = sorted(run_dir.glob("cfg-*.json"))
        for cfg in cfgs:
            name = cfg.stem[4:]
            ident_path = run_dir / f"bench-{name}.json"
            if not ident_path.exists():
                problems.append(f"{run_dir.name}/{name}: no bench record (child not spawned through the adapter)")
                continue
            ident = json.loads(ident_path.read_text())
            if ident["provider"] not in ((CORE, CORE_LEGACY, SQLITE) if arm == "legacy" else (V2,)):
                problems.append(f"{run_dir.name}/{name}: provider {ident['provider']} on arm {arm}")
            if ident.get("statements") is None:
                problems.append(f"{run_dir.name}/{name}: a wall run (no {INSTRUMENT_ENV}=1): no statements counted")
                continue
            cls = ident.get("store_class") or ""
            if (arm == "new") != cls.startswith("persistence.sqlite_v2."):
                problems.append(f"{run_dir.name}/{name}: store {cls!r} on arm {arm}")
            shas[arm].add(str(ident.get("product_sha")))
            for op, row in ident["statements"]["ops"].items():
                acc = per_arm[arm].setdefault(op, [0, 0])
                acc[0] += row["calls"]
                acc[1] += row["statements"]
        jobs = run_dir / "proc-jobs.json"
        if jobs.exists():
            failed = json.loads(jobs.read_text())["extra"].get("runner_errors") or []
            if failed:
                problems.append(f"{run_dir.name}/jobs: {len(failed)} failed job passes, first {failed[0]}")
        proc = run_dir / "proc-gateway.json"
        gw = run_dir / "bench-gateway.json"
        if proc.exists() and gw.exists() and json.loads(gw.read_text()).get("statements") is not None:
            n_turns = sum(1 for r in json.loads(proc.read_text())["rows"] if r[0] == "turn.wall")
            gw_ops = json.loads(gw.read_text())["statements"]["ops"]
            turns[arm][0] += n_turns
            turns[arm][1] += sum(v["statements"] for v in gw_ops.values())
    table = {}
    for op in sorted(set(per_arm["legacy"]) | set(per_arm["new"])):
        b, n = per_arm["legacy"].get(op), per_arm["new"].get(op)
        mb = round(b[1] / b[0], 3) if b and b[0] else None
        mn = round(n[1] / n[0], 3) if n and n[0] else None
        table[op] = {"baseline_per_call": mb, "sqlite_v2_per_call": mn, "baseline_calls": b[0] if b else 0,
                     "sqlite_v2_calls": n[0] if n else 0,
                     "ratio": round(mn / mb, 3) if mb and mn is not None else None}
    per_turn = {arm: (round(s / t, 2) if t else None) for arm, (t, s) in turns.items()}
    return {"problems": problems, "product_sha": {k: sorted(v) for k, v in shas.items()}, "per_op": table,
            "gateway_turn": {"baseline": per_turn["legacy"], "sqlite_v2": per_turn["new"],
                             "ratio": (round(per_turn["new"] / per_turn["legacy"], 3)
                                       if per_turn["legacy"] and per_turn["new"] else None)}}


def main(argv: list[str]) -> None:
    if argv[:1] == ["child"]:
        child(argv[1])
    elif argv[:1] == ["run"]:
        run(argv)
    elif argv[:1] == ["stmts"]:
        report = stmts(Path(argv[1]))
        print(json.dumps(report, indent=1))
        if report["problems"]:
            sys.exit(1)
    else:                                            # agg, agg-suite, estimate: the harness itself
        import runpy

        path = str(core_dir() / "harness.py")
        sys.argv = [path, *argv]
        runpy.run_path(path, run_name="__main__")


# ------------------------------------------------------------------ the adapter's own proofs (pytest this file)

#: One replayed turn shape (role, content length, tool calls, tool name, reasoning length, legacy id), as
#: ``ops.extract_shapes`` returns them: a question, a tool call, its result over 8 KiB, the final answer.
SHAPE = [("user", 60, [], None, 0, None), ("assistant", 120, [("terminal", 40)], None, 30, None),
         ("tool", 9000, [], "terminal", 0, None), ("assistant", 200, [], None, 0, None)]


def _prototype_ready() -> Optional[str]:
    core, s032 = os.environ.get("BENCH_CORE_DIR"), os.environ.get("S032")
    if not core or not s032:
        return "BENCH_CORE_DIR and S032 unset: the harness-driven proofs need spec 034's scripts/core and 032's battery"
    for need in (Path(core) / "harness.py", Path(core) / "ops.py", Path(s032) / "workload.py"):
        if not need.exists():
            return f"spec 034/032 benchmark scripts absent ({need})"
    return None


def _harness_modules() -> tuple[Any, Any]:
    """Spec 034's ``ops`` and ``core`` (loaded through ``harness``), or a skip naming what is missing."""
    import pytest

    reason = _prototype_ready()
    if reason:
        pytest.skip(reason)
    load_harness()
    return sys.modules["ops"], sys.modules["core"]


def _gateway_session(S: V2Store, sid: str) -> None:
    from persistence.conversation.sessions import NewSession

    S.store.sessions.create(NewSession(sid, "telegram", user_id="u501", chat_id="c501", chat_type="dm",
                                       session_key=f"agent:main:telegram:dm:{sid}"))


def _errors(R: Any) -> list[Any]:
    return [row for row in R.rows if row[7] is not None]


def test_the_harness_turns_run_on_sqlite_v2(tmp_path: Path):
    """The prototype's own turn code (``ops.gateway_turn``, ``ops.agent_turn``) runs every verb on the real provider
    without an error, and the writes land: 4 rows per turn, each admission settled, a delegate child linked."""
    import random

    from persistence.authority.admissions import AdmissionStatus

    ops, core = _harness_modules()
    S = V2Store(tmp_path, role="gateway", name="t", create=True)
    try:
        assert_v2(S)
        _gateway_session(S, "gw")
        R, content, rng = ops.Rec("gateway"), ops.Content(None, 0), random.Random(1)
        for k in range(3):
            ops.gateway_turn(S, R, "gw", "gw", SHAPE, k, content, "stress", rng, "gw-0", [0])
        assert _errors(R) == []
        row = S.store.sessions.get("gw")
        assert row.message_count == 12
        assert (row.chat_id, row.display_name) == ("cgw", "peer")              # the peer stamp landed
        settled = S.store.admissions.list(session_id="gw", pending_only=False)
        assert [a.status for a in settled] == [AdmissionStatus.TERMINAL] * 3
        assert S.lease_acquire("gw", "other")                 # every turn released its lease
        S.lease_release("gw", "other")
        for role, parent in (("cron", None), ("subagent", "gw")):
            sid = core.ulid()
            S.create_session(sid, role, parent=parent, link_kind="delegation")
            tid = ops.agent_turn_id(S, sid)
            ops.agent_turn(S, R, sid, tid, SHAPE, 0, content, "stress", rng, f"{role}-h")
            S.end_session(sid)
            row = S.store.sessions.get(sid)
            assert row.message_count == 4 and row.ended_at is not None
            assert (row.parent_session_id == "gw") is (parent is not None)
        assert _errors(R) == []
    finally:
        S.close()


def test_the_harness_turns_run_on_the_real_legacy_provider(tmp_path: Path):
    """``BENCH_BASELINE=sqlite``: the same turn code runs every verb on ``persistence.sqlite`` without an error."""
    import random

    ops, _ = _harness_modules()
    S = V2Store(tmp_path, role="gateway", name="t", create=True, provider=SQLITE)
    try:
        assert_legacy_py(S)
        _gateway_session(S, "gw")
        R, content, rng = ops.Rec("gateway"), ops.Content(None, 0), random.Random(1)
        for k in range(2):
            ops.gateway_turn(S, R, "gw", "gw", SHAPE, k, content, "stress", rng, "gw-0", [0])
        assert _errors(R) == []
        assert S.store.sessions.get("gw").message_count == 8
        assert S.head("gw") == 8
    finally:
        S.close()


def test_the_legacy_arm_runs_the_baseline_the_env_names(monkeypatch):
    monkeypatch.delenv(BASELINE_ENV, raising=False)
    assert (arm_provider("legacy"), arm_provider("new")) == (CORE, V2)
    monkeypatch.setenv(BASELINE_ENV, SQLITE)
    assert (arm_provider("legacy"), arm_provider("new")) == (SQLITE, V2)
    monkeypatch.delenv(INSTRUMENT_ENV, raising=False)
    assert not instrumented()                         # a wall run unless asked: zero observers
    monkeypatch.setenv(INSTRUMENT_ENV, "1")
    assert instrumented()


def test_head_reads_the_session_the_turn_appended_to(tmp_path: Path):
    """Once ``append`` has followed a closed root to its continuation tip, ``head`` reads the tip's count."""
    from persistence.conversation.messages import NewMessage

    S = V2Store(tmp_path, name="t", create=True)
    try:
        for sid in ("root", "tip"):
            S.create_session(sid, "cli")
        S.store.messages.append_batch("root", [NewMessage("user", "a")])
        S.store.messages.append_batch("tip", [NewMessage("user", "b"), NewMessage("assistant", "c")])
        assert S.head("root") == 1
        S.__dict__["_append_tips"] = {"root": "tip"}     # what append records after CompressionClosed
        assert S.head("root") == 2
    finally:
        S.close()


def test_stmts_flags_a_wall_run(tmp_path: Path):
    run_dir = tmp_path / "p95-stress-r0-new"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(json.dumps({"arm": "new"}))
    (run_dir / "cfg-gateway.json").write_text("{}")
    (run_dir / "bench-gateway.json").write_text(json.dumps({
        "name": "gateway", "role": "gateway", "provider": V2, "store_class": "persistence.sqlite_v2._backend.SQLiteV2Store",
        "product_sha": "abc", "instrumented": False, "statements": None}))
    assert stmts(tmp_path)["problems"] == [
        f"p95-stress-r0-new/gateway: a wall run (no {INSTRUMENT_ENV}=1): no statements counted"]


def test_the_reader_verbs_return_what_the_desktop_and_search_read(tmp_path: Path):
    import random

    ops, _ = _harness_modules()
    S = V2Store(tmp_path, role="gateway", name="t", create=True)
    try:
        _gateway_session(S, "gw")
        R = ops.Rec("gateway")
        ops.gateway_turn(S, R, "gw", "gw", SHAPE, 0, ops.Content(None, 0), "stress", random.Random(1), "gw-0", [0])
        S.store.search.feed_now()
        rows = S.list_sessions(50)
        assert [str(r.session.session_id) for r in rows] == ["gw"]
        page = S.page("gw", 1 << 40, 50)
        assert len(page.rows) == 4
        tool = next(r for r in page.rows if r.role == "tool")
        assert tool.content_truncated and tool.content_chars == 9000    # the desktop's 2048-char tool preview
        assert S.get_full("gw").message_count == 4
        assert S.read_conversation("gw", False) == 4 and S.read_conversation("gw") == 4
        assert S.search("socket") or S.search("gateway") or S.search("token")
        assert S.search("zzzunlikelyterm") == ()
        mid, _ = S.append("gw", None, "user", "one more", st=ops.Rec("x"))    # harness.child's wrapper passes st=
        assert mid == max(int(r.id) for r in S.page("gw", 1 << 40, 50).rows)
    finally:
        S.close()


def test_statements_are_counted_per_op_within_the_turn_budget(tmp_path: Path):
    """The child's counter attributes every holder statement to the op that ran it, none to no op, and the replayed
    41-call warm gateway turn stays within G1-06's 125 statements."""
    import random

    from tests.persistence_sqlite_v2 import statement_counting

    ops, _ = _harness_modules()
    counter = StatementCounter()
    inner = ops.Rec.op
    observer = lambda _h, sql, _many: counter.bump(sql)
    S = V2Store(tmp_path, role="gateway", name="t", create=True)
    try:
        _gateway_session(S, "gw")
        warm = ops.Rec("warm")
        ops.gateway_turn(S, warm, "gw", "gw", SHAPE, 0, ops.Content(None, 0), "stress", random.Random(1), "gw-0", [0])
        counter.wrap(ops.Rec)
        statement_counting.add_statement_observer(observer)
        R = ops.Rec("gateway")
        ops.gateway_turn(S, R, "gw", "gw", SHAPE, 1, ops.Content(None, 0), "stress", random.Random(1), "gw-0", [0])
        statement_counting.remove_statement_observer(observer)
        report = counter.report()
        assert report["unattributed"] == 0
        total = sum(v["statements"] for v in report["ops"].values())
        assert 0 < total <= 125, report
        assert sum(v["calls"] for v in report["ops"].values()) == len(R.rows)
        assert report["ops"]["messages.append"]["calls"] == 4 and report["ops"]["messages.append"]["statements"] >= 4
        assert report["ops"]["sessions.get"]["statements"] <= 2 * report["ops"]["sessions.get"]["calls"]   # G1-04
        with S.holder().read() as conn:
            conn.execute("SELECT 1").fetchone()
        assert counter.report()["unattributed"] == 0          # the observer is gone: nothing counted past the window
    finally:
        statement_counting.remove_statement_observer(observer)
        ops.Rec.op = inner
        S.close()


def test_the_baseline_counter_counts_calls_not_rows(tmp_path: Path):
    """The baseline's connection-level counter follows the same convention: one per execute or executemany,
    transaction control and PRAGMAs uncounted, statements outside any op unattributed."""
    ops, _ = _harness_modules()
    counter = StatementCounter()
    connect, inner = sqlite3.connect, ops.Rec.op
    try:
        counting_connections(counter)
        counter.wrap(ops.Rec)
        conn = sqlite3.connect(str(tmp_path / "x.db"), isolation_level=None)
        conn.execute("CREATE TABLE t(a)")

        def work() -> None:
            conn.execute("BEGIN")
            conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(50)])
            conn.execute("PRAGMA user_version").fetchone()
            conn.execute("SELECT COUNT(*) FROM t").fetchone()
            conn.execute("COMMIT")
        ops.Rec("x").op("op.work", work)
        conn.close()
    finally:
        sqlite3.connect, ops.Rec.op = connect, inner
    assert counter.report() == {"ops": {"op.work": {"calls": 1, "statements": 2}}, "unattributed": 1}


def test_the_baseline_counter_counts_the_real_legacy_provider(tmp_path: Path):
    """The real legacy provider opens through ``connect_tracked``, which passes its own connection factory: the
    counter keeps that factory (the fd tracking still registers) and still counts the provider's statements."""
    from hermes_cli import sqlite_safe_read

    counter = StatementCounter()
    connect = sqlite3.connect
    try:
        counting_connections(counter)
        conn = sqlite_safe_read.connect_tracked(tmp_path / "x.db", connect_fn=sqlite3.connect, isolation_level=None)
        assert sqlite_safe_read.has_live_connection(tmp_path / "x.db")
        conn.execute("CREATE TABLE t(a)")
        conn.execute("SELECT COUNT(*) FROM t").fetchone()
        conn.close()
    finally:
        sqlite3.connect = connect
    assert counter.report() == {"ops": {}, "unattributed": 2}


def test_a_child_without_its_provider_refuses_to_run(tmp_path: Path):
    """Children run only as spawned by ``run``: one started without the provider tag exits non-zero, and the spawner
    rewrites the harness's child command to this file with the tag set."""
    env = {k: v for k, v in os.environ.items() if k != PROVIDER_ENV}
    out = subprocess.run([sys.executable, "-B", __file__, "child", str(tmp_path / "cfg.json")], capture_output=True,
                         text=True, env=env, check=False)
    assert out.returncode != 0 and PROVIDER_ENV in out.stderr
    spawned: list[Any] = []
    spawner = _Spawner(V2, "abc")
    real = subprocess.Popen
    try:
        subprocess.Popen = lambda args, *a, **kw: spawned.append((args, kw)) or None  # type: ignore[assignment,misc]
        spawner.Popen([sys.executable, "-B", "/x/harness.py", "child", "/o/cfg-gateway.json"], stdout=None)
        spawner.Popen(["sync"])
    finally:
        subprocess.Popen = real  # type: ignore[misc]
    (args, kw), (other, other_kw) = spawned
    assert args == [sys.executable, "-B", str(Path(__file__).resolve()), "child", "/o/cfg-gateway.json"]
    assert kw["env"][PROVIDER_ENV] == V2 and kw["env"][SHA_ENV] == "abc"
    assert other == ["sync"] and "env" not in other_kw


def test_stmts_flags_a_child_that_ran_the_wrong_provider(tmp_path: Path):
    run_dir = tmp_path / "p95-stress-r0-new"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(json.dumps({"arm": "new"}))
    for name, provider, cls in (("gateway", V2, "persistence.sqlite_v2._backend.SQLiteV2Store"),
                                ("desktop0", CORE, "core.NewStore")):
        (run_dir / f"cfg-{name}.json").write_text("{}")
        (run_dir / f"bench-{name}.json").write_text(json.dumps({
            "name": name, "role": name.rstrip("0"), "provider": provider, "store_class": cls, "product_sha": "abc",
            "statements": {"ops": {"sessions.get": {"calls": 2, "statements": 2}}, "unattributed": 0}}))
    (run_dir / "cfg-search0.json").write_text("{}")
    report = stmts(tmp_path)
    assert sorted(report["problems"]) == sorted([
        "p95-stress-r0-new/desktop0: provider core on arm new", "p95-stress-r0-new/desktop0: store 'core.NewStore' on arm new",
        "p95-stress-r0-new/search0: no bench record (child not spawned through the adapter)"])
    assert report["per_op"]["sessions.get"]["sqlite_v2_per_call"] == 1.0


def test_the_sidebar_lists_like_the_baseline(tmp_path: Path):
    """Most recently active first, and only sessions holding a message (the baseline's ``list_sessions``)."""
    from persistence.conversation.messages import NewMessage

    S = V2Store(tmp_path, name="t", create=True)
    try:
        for sid in ("old", "empty", "new"):
            S.create_session(sid, "cli")
        S.store.messages.append_batch("new", [NewMessage("user", "hi")])
        S.store.messages.append_batch("old", [NewMessage("user", "hi again")])
        assert [str(r.session.session_id) for r in S.list_sessions(50)] == ["old", "new"]
    finally:
        S.close()


def test_a_failing_job_fails_its_pass_and_is_kept(tmp_path: Path):
    """A job the runner retried still counts: its pass raises (an error row) and the failure stays recorded."""
    from persistence.sqlite_v2.projections import runner as runner_mod

    S = V2Store(tmp_path, name="t", create=True)
    calls: list[int] = []

    def flaky(holder: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise ZeroDivisionError("division by zero")
    runner_mod.register_job("bench-flaky", flaky, every_s=1.0)
    try:
        runner, failures = runner_mod.JobRunner(S.holder(), owner="bench-test"), []
        now = time.time()
        try:
            job_pass(runner, failures, lambda: 0.0)
            raise AssertionError("the failing pass did not raise")
        except RuntimeError as exc:
            assert "bench-flaky" in str(exc)
        assert failures == [[0.0, {"bench-flaky": "ZeroDivisionError('division by zero')"}]]
        job_pass(runner, failures, lambda: 0.0)                              # not due yet: no new failure
        assert len(failures) == 1 and len(calls) == 1
        runner._due["bench-flaky"] = now                                     # due again: it succeeds and clears
        job_pass(runner, failures, lambda: 1.0)
        assert len(calls) == 2 and len(failures) == 1 and "bench-flaky" not in runner.errors
        runner.stop()
    finally:
        runner_mod.unregister_job("bench-flaky")
        S.close()


def test_a_sqlite_v2_child_refuses_a_missing_store(tmp_path: Path):
    """A child (the sampler included, which the harness never gives a store) opens and checks its provider before it
    signals ready; pointed at a directory without a sqlite-v2 store it exits non-zero and creates none."""
    _harness_modules()
    cfg = tmp_path / "cfg-sampler.json"
    cfg.write_text(json.dumps({"name": "sampler", "role": "sampler", "dir": str(tmp_path / "nowhere"), "out": str(tmp_path)}))
    env = {**os.environ, PROVIDER_ENV: V2}
    out = subprocess.run([sys.executable, "-B", __file__, "child", str(cfg)], capture_output=True, text=True, env=env,
                         check=False)
    assert out.returncode != 0 and "no sqlite-v2 store" in out.stderr, out.stderr[-500:]
    assert not (tmp_path / "nowhere").exists()
    assert "store_class" not in json.loads((tmp_path / "bench-sampler.json").read_text())


def test_a_refused_rerun_leaves_the_earlier_runs_meta_alone(tmp_path: Path):
    """The harness refuses an existing OUT; the adapter annotates only the meta its own run wrote."""
    import pytest

    _harness_modules()
    h = load_harness()
    out = tmp_path / "p95-stress-r0-new"
    out.mkdir()
    meta = {"arm": "new", "provider": V2, "product_sha": "abc"}
    (out / "meta.json").write_text(json.dumps(meta))
    spawner = h.subprocess
    try:
        with pytest.raises(SystemExit, match="OUT exists"):
            run(["run", "--arm", "legacy", "--new", str(tmp_path), "--today", str(tmp_path / "t.db"),
                 "--scenario", "p95", "--mode", "stress", "--out", str(out)])
    finally:
        h.subprocess = spawner
    assert json.loads((out / "meta.json").read_text()) == meta


def test_raw_arms_issue_the_exact_034_prototype_statements(tmp_path: Path):
    """``BENCH_BASELINE=core-legacy`` (``RawLegacyStore``) issues the exact same SQL statements as spec 034's
    ``core.LegacyStore`` on ``read_conversation`` and ``list_sessions`` (including active, compacted, removed, and
    compression-chain tip rows) while fetching tuples only with zero per-row dict/dedupe construction."""
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession

    _ops, core = _harness_modules()
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    # Build a real schema-33 legacy DB with a normal session and a compression-chained session (active, compacted, removed).
    S = V2Store(legacy_dir, role="gateway", name="seed", create=True, provider=SQLITE)
    try:
        S.store.sessions.create(NewSession("s-root", "telegram", user_id="u1", chat_id="c1", chat_type="dm"))
        S.store.messages.append_batch("s-root", [NewMessage("user", "hello"), NewMessage("assistant", "world")])
        S.store.sessions.create(NewSession("s-tip", "telegram", user_id="u1", chat_id="c1", chat_type="dm",
                                           parent_session_id="s-root"))
        S.store.messages.append_batch("s-tip", [NewMessage("user", "continued"), NewMessage("assistant", "done")])
        S.store.sessions.create(NewSession("s-plain", "cli"))
        S.store.messages.append_batch("s-plain", [NewMessage("user", "plain"), NewMessage("assistant", "ok")])
    finally:
        S.close()
    db_path = legacy_dir / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("UPDATE sessions SET ended_at = 1000.0, end_reason = 'compression' WHERE id = 's-root'")
    conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 's-root' AND role = 'user'")
    conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE session_id = 's-root' AND role = 'assistant'")
    conn.commit()
    conn.close()

    def trace_ops(store_cls: type) -> dict[str, list[str]]:
        traced: dict[str, list[str]] = {}
        st = store_cls(db_path, read_only=True)
        try:
            real_conn = st.rd
            for op_name, fn in (
                ("read_conversation(tip)", lambda: st.read_conversation("s-tip")),
                ("read_conversation(plain)", lambda: st.read_conversation("s-plain")),
                ("list_sessions(50)", lambda: st.list_sessions(50)),
                ("page(50)", lambda: st.page("s-tip", 10**9, 50)),
                ("totals", lambda: st.totals("s-tip")),
                ("get_full", lambda: st.get_full("s-tip")),
                ("get_core", lambda: st.get_core("s-tip")),
                ("head", lambda: st.head("s-tip")),
            ):
                sqls: list[str] = []
                real_conn.set_trace_callback(sqls.append)
                try:
                    fn()
                finally:
                    real_conn.set_trace_callback(None)
                traced[op_name] = [" ".join(s.split()) for s in sqls]
        finally:
            if hasattr(st, "close"):
                st.close()
            else:
                rd = getattr(st.local, "rd", None)
                if rd is not None:
                    rd.close()
        return traced

    proto_sql = trace_ops(core.LegacyStore)
    raw_sql = trace_ops(_make_raw_legacy_store(core))
    assert raw_sql == proto_sql, f"statement mismatch:\nraw={raw_sql}\nproto={proto_sql}"
    assert arm_provider("legacy") == CORE
    prev = os.environ.get(BASELINE_ENV)
    try:
        os.environ[BASELINE_ENV] = CORE_LEGACY
        assert arm_provider("legacy") == CORE_LEGACY
    finally:
        if prev is None:
            os.environ.pop(BASELINE_ENV, None)
        else:
            os.environ[BASELINE_ENV] = prev


if __name__ == "__main__":
    main(sys.argv[1:])
