"""22-repository benchmark: Real Python legacy ``persistence/sqlite/`` vs Real Python ``persistence/sqlite_v2/``.

Every verb in :data:`VERBS` is one repository call a product path makes, written once against the persistence
protocols and run on both providers; together they cover all 22 ``CAPABILITY_ATTRIBUTES`` across the 8 sqlite-v2
domain packages. Each provider runs in its own child process (``child``) over its own fresh APFS clone of the fixture,
and the parent drives the children verb by verb over JSON lines, rotating their order every rep:

    bench_22repos.py --fixture DIR [--before-ref REF] [--reps 5] [--fail-on-regress] [--out-json P] [--out-md P]

- **wall pass:** zero statement observers attached (asserted in each sqlite-v2 child); per verb, an untimed call
  sizes the rep (enough calls for ~60 ms, 3 to 200) and an untimed rep warms each arm's clone (a fresh clone's page
  cache starts cold), then ``--reps`` interleaved reps per arm; a rep's value is its mean ms per call.
- **split pass** (separate children and clones, skipped with ``--no-split``): after one untimed rep, SQL ms vs
  Python ms per call, top-level statements per call and the heaviest Python functions (see :class:`_SqlClock`); a
  statement observer is attached to sqlite-v2.
- **arms:** ``after`` (sqlite-v2 from this checkout), ``legacy`` (``persistence/sqlite`` from this checkout, the
  reported "vs Real Legacy Python" column, never gated) and, with ``--before-ref``, ``before`` (sqlite-v2 from a clean
  ``git archive`` of REF in scratch, driven by this file's verbs so both sides run the same workload).
- **Gate C** (``--before-ref``): a verb regresses only when ``after_median > before_median * 1.10 AND after_median >
  before_max``, or when it raises after but not before; prints ``GATE_C_OK`` or ``GATE_C_FAIL`` (exit 1 with
  ``--fail-on-regress``). Every delta over 5% is reported. The total wall runtime is always printed.

Every run holds the host-wide ``<fixture>/.bench.lock`` flock from clone to teardown, so parallel workers never time
each other. ``build-fixture`` builds the fixture once from the pinned snapshot: ``hermes sessions migrate-store
--yes`` runs only with ``HERMES_HOME`` set to a throwaway directory beside the fixture, asserted outside ``~/.hermes``.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

REPO = Path(__file__).resolve().parents[2]
LIVE_HOME = (Path.home() / ".hermes").resolve()
V2_FILES = ("state.db", "projections.db", "payloads.db")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def assert_outside_live_home(path: Path, what: str, live: Path = LIVE_HOME) -> Path:
    """The live-store guard: ``path`` resolves outside ``~/.hermes`` (never the live home nor anything under it)."""
    resolved = path.expanduser().resolve()
    if resolved == live or live in resolved.parents:
        raise SystemExit(f"FATAL: {what} {resolved} is inside the live Hermes home {live}")
    return resolved


def _clone(src: Path, dst: Path) -> None:
    """An APFS clone (``cp -c``) when the filesystem offers one, a byte copy otherwise."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True, check=False).returncode != 0:
        shutil.copyfile(src, dst)


def scrub_uncarried(db: Path) -> dict[str, int]:
    """Delete, from a scratch copy, the rows of every family the migrator refuses (its own table and key lists), and
    prove the migrator's check then finds none. Returns rows deleted per table or ``state_meta:<prefix>``."""
    sys.path.insert(0, str(REPO))
    from persistence.sqlite_v2.migrate._forward import _UNCARRIED_TABLES, unsupported_families
    from persistence.sqlite_v2.migrate._fwd_families import UNSUPPORTED_KEY_FAMILIES

    conn = sqlite3.connect(db, isolation_level=None)
    try:
        present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        out: dict[str, int] = {}
        conn.execute("BEGIN IMMEDIATE")
        for table in _UNCARRIED_TABLES:
            if table in present:
                n = conn.execute(f"DELETE FROM {table}").rowcount
                if n:
                    out[table] = n
        if "state_meta" in present:
            for prefix in UNSUPPORTED_KEY_FAMILIES:
                n = conn.execute("DELETE FROM state_meta WHERE substr(key, 1, ?) = ?", (len(prefix), prefix)).rowcount
                if n:
                    out[f"state_meta:{prefix}"] = n
        conn.execute("COMMIT")
        left = unsupported_families(conn)
    finally:
        conn.close()
    if left:
        raise SystemExit(f"FATAL: families still uncarried after the scrub: {left}")
    return out


def build_fixture(snapshot: Path, fixture: Path, expect_sha: str | None, accept_staged: bool = False) -> dict[str, Any]:
    fixture = assert_outside_live_home(fixture, "fixture")
    snapshot = snapshot.resolve()
    if (fixture / "MANIFEST.json").exists():
        raise SystemExit(f"{fixture}/MANIFEST.json exists: the fixture is built once (remove it to rebuild)")
    t0 = time.time()
    src_sha = _sha256(snapshot)
    if expect_sha and src_sha != expect_sha:
        raise SystemExit(f"FATAL: snapshot sha256 {src_sha} != expected {expect_sha}")
    home = assert_outside_live_home(fixture / ".build-home", "HERMES_HOME")
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True)
    source = home.parent / ".build-source.db"
    if source.exists():
        source.unlink()
    _clone(snapshot, source)
    scrubbed = scrub_uncarried(source)
    _clone(source, home / "state.db")
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    env["HERMES_HOME"] = str(home)
    # hard pre-command check: the command's home is the throwaway copy, never the live home
    if assert_outside_live_home(Path(env["HERMES_HOME"]), "HERMES_HOME") != home:
        raise SystemExit(f"FATAL: HERMES_HOME {env['HERMES_HOME']} is not the throwaway home {home}")
    cmd = [str(REPO / "scripts" / "run-in-hermes-env"), "python3", "-m", "hermes_cli.main", "sessions",
           "migrate-store", "--yes"]
    tm = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, check=False)
    migrate_s = round(time.time() - tm, 1)
    (fixture / "build-migrate.log").parent.mkdir(parents=True, exist_ok=True)
    (fixture / "build-migrate.log").write_text(proc.stdout + "\n--- stderr\n" + proc.stderr)
    out_dir, failed_checks = home, None
    if proc.returncode != 0:
        checks = home / "state.db.v2-migration" / "CHECKS.json"
        staged = home / "state.db.v2-migration" / "staged"
        if not (accept_staged and "(checks_failed)" in proc.stdout and checks.exists()
                and all((staged / n).exists() for n in V2_FILES)):
            raise SystemExit(f"migrate-store exited {proc.returncode}; see {fixture / 'build-migrate.log'}")
        # --accept-staged: the command migrated and staged every file, then its post-migration checks refused the
        # switch; the fixture takes the staged files it wrote and the manifest records which checks failed
        failed_checks = [c for c in json.loads(checks.read_text())["checks"] if not c["pass"]]
        out_dir = staged
    (fixture / "v2").mkdir(exist_ok=True)
    for name in V2_FILES:
        for suffix in ("-wal", "-shm"):
            side = out_dir / (name + suffix)
            if side.exists() and suffix == "-wal" and side.stat().st_size:
                raise SystemExit(f"{name}{suffix} left beside the migrated store: not checkpointed")
            if side.exists():
                side.unlink()
        os.replace(out_dir / name, fixture / "v2" / name)
    legacy = fixture / "legacy" / "state.db"
    legacy.parent.mkdir(exist_ok=True)
    os.replace(source, legacy)                       # the same scrubbed copy the migration read
    conn = sqlite3.connect(legacy)
    mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    for suffix in ("-wal", "-shm"):
        p = legacy.with_name(legacy.name + suffix)
        if p.exists():
            p.unlink()

    def schema(path: Path) -> dict[str, Any]:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return {"user_version": c.execute("PRAGMA user_version").fetchone()[0],
                    "application_id": c.execute("PRAGMA application_id").fetchone()[0],
                    "journal_mode": c.execute("PRAGMA journal_mode").fetchone()[0],
                    "page_size": c.execute("PRAGMA page_size").fetchone()[0]}
        finally:
            c.close()

    files = {"legacy/state.db": legacy, **{f"v2/{n}": fixture / "v2" / n for n in V2_FILES}}
    manifest = {
        "source": {"path": str(snapshot), "bytes": snapshot.stat().st_size, "sha256": src_sha},
        "outputs": {k: {"bytes": p.stat().st_size, "sha256": _sha256(p), "schema": schema(p)} for k, p in files.items()},
        "legacy_journal_mode": mode,
        "scrubbed_before_migration": {
            "why": ("migrate-store refuses a store holding families it does not carry yet "
                    "(persistence.sqlite_v2.migrate._forward.unsupported_families); those rows are deleted from the "
                    "scratch copy, and the same scrubbed copy is the legacy fixture, so both providers read the same data"),
            "rows_deleted": scrubbed},
        "built_from": {"repo": str(REPO), "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                                                     capture_output=True, text=True,
                                                                     check=False).stdout.strip()},
        "migrate_store_s": migrate_s,
        "migrate_store_exit": proc.returncode,
        "migrate_store_failed_checks": failed_checks,
        "v2_files_from": "migrate-store switched home" if failed_checks is None else
                         "migrate-store staged/ (switch refused by its post-migration checks; --accept-staged)",
        "cache_policy": ("read-only fixture; every benchmark run clones fresh working copies (cp -c) into scratch "
                         "under the host-wide flock .bench.lock; providers run their own default PRAGMAs"),
        "built_s": round(time.time() - t0, 1),
    }
    for p in files.values():
        p.chmod(0o444)
    (fixture / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(home)
    if _sha256(snapshot) != src_sha:
        raise SystemExit("FATAL: the snapshot changed during the build")
    return manifest


# ------------------------------------------------------------------ the verb catalog (one definition, both providers)


@dataclass(frozen=True)
class Verb:
    """One timed repository call: ``fn(ctx)`` against ``ctx.store``; ``package`` is the sqlite-v2 domain package that
    serves it, ``providers`` the providers it runs on (a verb with no legacy counterpart is sqlite-v2 only)."""

    name: str
    attribute: str
    package: str
    fn: Callable[[Any], Any]
    write: bool = False
    providers: tuple[str, ...] = ("legacy", "v2")
    expect: Optional[str] = None                     # the error class a not-found contract path raises by design


class Ctx:
    """What a verb reads: the store handle, the sampled sessions (rotated by call index), the bench session, epoch."""

    def __init__(self, store: Any, sessions: dict[str, list[str]], work: Path) -> None:
        self.store, self.work = store, work
        self.long, self.medium, self.small = sessions["long"], sessions["medium"], sessions["small"]
        self.all = self.long + self.medium + self.small
        self.terms = list(SEARCH_TERMS)
        self.i = 0
        self.bench_sid = f"bench22-{os.getpid()}"
        self._epoch: Optional[int] = None

    def sid(self) -> str:
        return self.all[self.i % len(self.all)]

    def long_sid(self) -> str:
        return self.long[self.i % len(self.long)]

    def epoch(self) -> int:
        if self._epoch is None:
            self._epoch = self.store.runtime.begin_epoch(instance_id=f"bench22-{os.getpid()}")
        return self._epoch


SEARCH_TERMS = ("sqlite", "gateway", "docker", "telegram", "migration", "error")
DAY = 86400.0


def _m(mod: str) -> Any:
    import importlib

    return importlib.import_module(mod)


def _conv(name: str) -> Any:
    return getattr(_m("persistence.conversation.sessions"), name, None) or getattr(
        _m("persistence.conversation.messages"), name)


def _append_one(c: Ctx, sid: str) -> Any:
    NewMessage = _conv("NewMessage")
    return c.store.messages.append_batch(sid, [NewMessage("user", f"bench row {c.i} " + "x" * 200)])


def _usage_cycle(c: Ctx) -> Any:
    usage = _m("persistence.conversation.usage")
    tokens = usage.TokenCounts(input_tokens=1200 + c.i % 997, output_tokens=150, cache_read_tokens=600)
    c.store.usage.queue_usage(c.bench_sid, usage.UsageDelta(tokens=tokens, api_call_count=1, estimated_cost_usd=0.002))
    return c.store.usage.flush_usage()


def _lease_cycle(c: Ctx) -> Any:
    co = c.store.coordination
    got = co.try_acquire_turn_lease(session_id=c.bench_sid, holder="bench22", ttl_seconds=300.0)
    co.turn_lease_expires_at(session_id=c.bench_sid, holder="bench22")
    co.release_turn_lease(session_id=c.bench_sid, holder="bench22")
    return got


def _admission_cycle(c: Ctx) -> Any:
    a, ep = c.store.admissions, c.epoch()
    rec, _ = a.admit(epoch=ep, principal_id="bench22", session_id=c.bench_sid, request_id=f"r{os.getpid()}-{c.i}",
                     payload={"input": "bench"})
    claimed = a.claim(epoch=ep, session_id=c.bench_sid)
    if claimed:
        a.settle(epoch=ep, admission_id=claimed.admission_id, generation=claimed.generation, outcome="completed",
                 result={"k": c.i})
    return rec.admission_id


def _page(c: Ctx) -> Any:
    m = _m("persistence.conversation.messages")
    return c.store.messages.read_transcript_page(
        c.long_sid(), m.TranscriptRead(view=m.TranscriptView.DISPLAY, limit=50, latest=True, tool_preview_chars=2048)).rows


def _list_sessions(c: Ctx) -> Any:
    s = _m("persistence.conversation.sessions")
    return c.store.sessions.list_sessions(s.SessionQuery(order=s.SessionOrder.LAST_ACTIVE, min_message_count=1),
                                          s.SessionWindow(limit=50, offset=0), include_preview=True)


def _get_totals(c: Ctx) -> Any:
    row = c.store.sessions.get(c.sid())
    return None if row is None else (row.message_count, row.tool_call_count, row.input_tokens, row.estimated_cost_usd)


def _route_upsert(c: Ctx) -> Any:
    return c.store.routing.upsert_routing_entry(f"agent:main:bench22:dm:{c.bench_sid}",
                                                json.dumps({"session_id": c.bench_sid, "k": c.i}))


VERBS: tuple[Verb, ...] = (
    # conversation: sessions
    Verb("sessions.get", "sessions", "conversation", lambda c: c.store.sessions.get(c.sid())),
    Verb("sessions.get+totals", "sessions", "conversation", _get_totals),
    Verb("sessions.get_title", "sessions", "conversation", lambda c: c.store.sessions.get_title(c.sid())),
    Verb("sessions.list_sessions(50)", "sessions", "conversation", _list_sessions),
    Verb("sessions.count_sessions", "sessions", "conversation",
         lambda c: c.store.sessions.count_sessions(_conv("SessionCountQuery")())),
    Verb("sessions.list_recent_sessions", "sessions", "conversation",
         lambda c: c.store.sessions.list_recent_sessions(_conv("RecentBrowseQuery")(limit=20))),
    Verb("sessions.touch_activity", "sessions", "conversation",
         lambda c: c.store.sessions.touch_activity(c.bench_sid, description=f"bench {c.i}"), write=True),
    # conversation: messages
    Verb("messages.read_transcript_page(50)", "messages", "conversation", _page),
    Verb("messages.read_conversation(model)", "messages", "conversation",
         lambda c: len(c.store.messages.read_conversation(c.sid(), _conv("ConversationRequest")(repair_alternation=True)))),
    Verb("messages.display_count", "messages", "conversation", lambda c: c.store.messages.display_count(c.sid())),
    Verb("messages.latest_conversation_role", "messages", "conversation",
         lambda c: c.store.messages.latest_conversation_role(c.sid())),
    Verb("messages.append(bench)", "messages", "conversation", lambda c: _append_one(c, c.bench_sid), write=True),
    # conversation: lineage, search, usage
    Verb("lineage.tip", "lineage", "conversation", lambda c: c.store.lineage.tip(c.sid())),
    Verb("lineage.lineage", "lineage", "conversation", lambda c: c.store.lineage.lineage(c.sid())),
    Verb("lineage.conversation_root", "lineage", "conversation", lambda c: c.store.lineage.conversation_root(c.sid())),
    Verb("search.search_messages", "search", "projections",
         lambda c: c.store.search.search_messages(c.terms[c.i % len(c.terms)], limit=20)),
    Verb("usage.usage_totals", "usage", "projections",
         lambda c: c.store.usage.usage_totals(_m("persistence.conversation.usage").UsageTotalsQuery())),
    Verb("usage.recent_route", "usage", "conversation", lambda c: c.store.usage.recent_route(c.sid())),
    Verb("usage.queue+flush", "usage", "conversation", _usage_cycle, write=True),
    Verb("usage_analytics.daily_usage(30d)", "usage_analytics", "projections",
         lambda c: c.store.usage_analytics.daily_usage(started_after=time.time() - 30 * DAY)),
    Verb("usage_analytics.session_usage_by_model(30d)", "usage_analytics", "projections",
         lambda c: c.store.usage_analytics.session_usage_by_model(started_after=time.time() - 30 * DAY)),
    # authority
    Verb("admissions.list", "admissions", "authority", lambda c: c.store.admissions.list(session_id=c.sid())),
    Verb("admissions.list_unknown", "admissions", "authority", lambda c: c.store.admissions.list_unknown()),
    Verb("admissions.admit+claim+settle", "admissions", "authority", _admission_cycle, write=True),
    Verb("runtime.current_epoch", "runtime", "authority", lambda c: c.store.runtime.current_epoch()),
    Verb("runtime.retired_session", "runtime", "authority", lambda c: c.store.runtime.retired_session(c.sid())),
    Verb("bindings.local_session_ids", "bindings", "authority", lambda c: c.store.bindings.local_session_ids()),
    Verb("bindings.history_bindings", "bindings", "authority", lambda c: c.store.bindings.history_bindings(c.all)),
    Verb("coordination.list_active_turn_lease_ids", "coordination", "authority",
         lambda c: c.store.coordination.list_active_turn_lease_ids()),
    Verb("coordination.list_inflight_delegations", "coordination", "authority",
         lambda c: c.store.coordination.list_inflight_delegations()),
    Verb("coordination.lease_cycle", "coordination", "authority", _lease_cycle, write=True),
    # workers
    Verb("worker_executions.has_live_worker", "worker_executions", "workers",
         lambda c: c.store.worker_executions.has_live_worker()),
    Verb("worker_executions.execution_session", "worker_executions", "workers",
         lambda c: c.store.worker_executions.execution_session(execution_id="bench22-none")),
    # housekeeping
    Verb("maintenance.count_prune_matches(90d)", "maintenance", "housekeeping",
         lambda c: c.store.maintenance.count_prune_matches(90)),
    Verb("maintenance.list_idle_archive_candidates(30d)", "maintenance", "housekeeping",
         lambda c: len(c.store.maintenance.list_idle_archive_candidates(30))),
    Verb("maintenance.export_session", "maintenance", "housekeeping",
         lambda c: c.store.maintenance.export_session(c.medium[c.i % len(c.medium)]) is not None),
    Verb("state_meta.get", "state_meta", "housekeeping", lambda c: c.store.state_meta.get("bench22.key")),
    Verb("state_meta.set", "state_meta", "housekeeping",
         lambda c: c.store.state_meta.set("bench22.key", str(c.i)), write=True),
    Verb("state_meta.list_prefix", "state_meta", "housekeeping", lambda c: c.store.state_meta.list_prefix("bench22.")),
    Verb("profile_identity.rekey_profile(absent)", "profile_identity", "housekeeping",
         lambda c: c.store.profile_identity.rekey_profile("bench22-absent-a", "bench22-absent-b"), write=True),
    # gateway
    Verb("routing.load_routing_entries", "routing", "gateway", lambda c: len(c.store.routing.load_routing_entries())),
    Verb("routing.routing_entry_for_session", "routing", "gateway",
         lambda c: c.store.routing.routing_entry_for_session(c.sid())),
    Verb("routing.upsert_routing_entry", "routing", "gateway", _route_upsert, write=True),
    Verb("hosted_rooms.list_rooms", "hosted_rooms", "gateway",
         lambda c: c.store.hosted_rooms.list_rooms(placement="profile")),
    Verb("hosted_rooms.transport_binding", "hosted_rooms", "gateway",
         lambda c: c.store.hosted_rooms.transport_binding(c.sid())),
    Verb("hosted_room_peers.list_room_link_records", "hosted_room_peers", "gateway",
         lambda c: c.store.hosted_room_peers.list_room_link_records(placement="profile")),
    Verb("hosted_room_peers.owes_room_grant_revokes", "hosted_room_peers", "gateway",
         lambda c: c.store.hosted_room_peers.owes_room_grant_revokes(placement="profile")),
    Verb("hosted_room_replicas.replica_state(missing)", "hosted_room_replicas", "gateway",
         lambda c: c.store.hosted_room_replicas.replica_state(placement="profile", room_id="bench22-room"),
         expect="ReplicaError"),
    Verb("hosted_room_driver.list_tasks", "hosted_room_driver", "gateway",
         lambda c: c.store.hosted_room_driver.list_tasks(placement="profile", room_id="bench22-room")),
    Verb("hosted_room_policy.snapshot(missing)", "hosted_room_policy", "gateway",
         lambda c: c.store.hosted_room_policy.snapshot(placement="profile", room_id="bench22-room", latest_seq=0),
         expect="RoomNotFoundError"),
    Verb("hosted_room_attachments.prepare", "hosted_room_attachments", "gateway",
         lambda c: c.store.hosted_room_attachments.prepare(placement="profile")),
    # admin/health
    Verb("health.storage_state", "health", "admin", lambda c: c.store.health.storage_state()),
    Verb("health.probe", "health", "admin", lambda c: c.store.health.probe()),
    # migrate (sqlite-v2 only: the migration ledger read ``migrate-store --status`` makes)
    Verb("migrate.status", "-", "migrate",
         lambda c: _m("persistence.sqlite_v2.migrate").status(c.work), providers=("v2",)),
)

PACKAGES = ("conversation", "authority", "gateway", "housekeeping", "workers", "projections", "admin", "migrate")


def _fingerprint(value: Any) -> str:
    """A provider-neutral shape of a verb's result: type and length (values differ by design across providers)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return f"{type(value).__name__}"
    try:
        return f"{type(value).__name__}[{len(value)}]"
    except TypeError:
        return type(value).__name__


# ------------------------------------------------------------------ the child: one provider on one tree


def _sample_sessions(legacy_db: Path) -> dict[str, list[str]]:
    """Deterministic targets from the fixture: the 3 longest root sessions, 3 around the median of those holding at
    least 10 messages, and 2 holding 1 to 5."""
    conn = sqlite3.connect(f"file:{legacy_db}?mode=ro", uri=True)
    try:
        base = "FROM sessions WHERE parent_session_id IS NULL AND message_count {} ORDER BY message_count DESC, id"
        long = [r[0] for r in conn.execute(f"SELECT id {base.format('> 0')} LIMIT 3")]
        mids = [r[0] for r in conn.execute(f"SELECT id {base.format('>= 10')}")]
        mid = mids[len(mids) // 2 - 1: len(mids) // 2 + 2]
        small = [r[0] for r in conn.execute(f"SELECT id {base.format('BETWEEN 1 AND 5')} LIMIT 2")]
    finally:
        conn.close()
    return {"long": long, "medium": mid, "small": small}


def _open_store(provider: str, work: Path) -> tuple[Any, Any]:
    import persistence_assembly

    scope = persistence_assembly.profile_scope(home=work)
    if provider == "v2":
        from persistence.sqlite_v2._backend import SQLiteV2Backend

        backend = SQLiteV2Backend({scope.hermes_home_key: work / "state.db"})
    else:
        from persistence.sqlite import SQLiteBackend               # the public name loads every repository

        backend = SQLiteBackend({scope.hermes_home_key: work / "state.db"})
    store = backend.open(scope)
    if hasattr(store, "ready"):
        store.ready()
    return backend, store


class _SqlClock:
    """The instrumented pass's split, under ``cProfile`` with builtins: SQL ms is the ``tottime`` of sqlite3's C methods
    (execute, executemany, fetch*, commit; time in Python callbacks they invoke stays Python), Python ms the rest of
    the profiled wall. Top-level statements are counted by a trace callback on every connection opened after
    ``install`` (transaction control and PRAGMAs uncounted). Cursor iteration runs in C without a profile entry, so
    it counts as Python time. Profiling inflates the wall; compare the split between providers, not with the wall pass."""

    def __init__(self) -> None:
        self.statements = 0
        self._prof: Any = None

    def install(self) -> None:
        connect = sqlite3.connect
        clock = self

        def traced(*a: Any, **kw: Any) -> sqlite3.Connection:
            conn = connect(*a, **kw)
            conn.set_trace_callback(clock._trace)
            return conn
        sqlite3.connect = traced  # type: ignore[assignment]

    def _trace(self, sql: str) -> None:
        head = sql.lstrip().split(None, 1)
        if head and not head[0].startswith("--") and head[0].upper().rstrip(";") not in _UNCOUNTED:
            self.statements += 1

    def start(self) -> None:
        import cProfile

        self.statements = 0
        self._prof = cProfile.Profile(builtins=True)
        self._prof.enable()

    def stop(self, calls: int) -> dict[str, Any]:
        """Stop and return the SQL ms and the 5 heaviest non-SQL functions by own time, each per call."""
        import pstats

        self._prof.disable()
        stats = pstats.Stats(self._prof).stats  # type: ignore[attr-defined]
        sql = sum(tt for (path, _, name), (_, _, tt, _, _) in stats.items() if path == "~" and "sqlite3." in name)
        top = sorted(((tt, f"{Path(path).name}:{line}:{name}" if path != "~" else name)
                      for (path, line, name), (_, _, tt, _, _) in stats.items()
                      if not (path == "~" and ("sqlite3." in name or "_lsprof" in name)) and "bench_22repos" not in path),
                     reverse=True)[:5]
        return {"sql_ms": sql * 1000, "top_python": [[label, round(tt * 1000 / calls, 4)] for tt, label in top]}


_UNCOUNTED = {"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE", "PRAGMA"}


def child(argv: list[str]) -> int:
    """``child --tree T --provider legacy|v2 --work W --sessions JSON --mode wall|split``: open the store under ``W``
    from tree ``T``, then answer JSON-line commands on stdin (``{"verb", "calls"}`` or ``{"quit"}``)."""
    ap = argparse.ArgumentParser(prog="bench_22repos.py child")
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--provider", required=True, choices=("legacy", "v2"))
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--mode", required=True, choices=("wall", "split"))
    a = ap.parse_args(argv)
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                                    # product prints go to stderr, never into the protocol
    work = assert_outside_live_home(a.work, "work dir")
    if Path(os.environ.get("HERMES_HOME", "")).resolve() != work:
        raise SystemExit(f"FATAL: HERMES_HOME must be the work dir {work}")
    tree = a.tree.resolve()
    sys.path[:] = [str(tree)] + [p for p in sys.path if Path(p or ".").resolve() not in (Path(__file__).parent.resolve(),
                                                                                           REPO)]
    clock = _SqlClock()
    if a.mode == "split":
        clock.install()
    t0 = time.perf_counter()
    backend, store = _open_store(a.provider, work)
    pkg = _m("persistence.sqlite_v2" if a.provider == "v2" else "persistence.sqlite")
    if not Path(pkg.__file__).resolve().is_relative_to(tree):
        raise SystemExit(f"FATAL: imported {pkg.__name__} from {pkg.__file__}, not from the tree {tree}")
    if a.provider == "v2":
        from persistence.sqlite_v2 import _holder

        # A tree before Stage 2 keeps its observers on the holder; from Stage 2 on, counting is the tests' factory.
        observers = list(getattr(_holder, "_statement_observers", ()))
        if getattr(_holder, "_lend_factory", None) is not None:
            observers.append(_holder._lend_factory)
        if a.mode == "wall" and observers:
            raise SystemExit(f"FATAL: the wall pass runs with zero statement observers, found {len(observers)}")
        if a.mode == "split":
            if hasattr(_holder, "add_statement_observer"):   # a tree before Stage 2: no factory module exists there
                _holder.add_statement_observer(lambda _h, _sql, _many: None)
            else:
                counting = _m("tests.persistence_sqlite_v2.statement_counting")
                counting.install()
                counting.add_statement_observer(lambda _h, _sql, _many: None)
    ctx = Ctx(store, json.loads(a.sessions), work)
    NewSession = _conv("NewSession")
    store.sessions.create(NewSession(ctx.bench_sid, "cli"))
    open_s = time.perf_counter() - t0
    by_name = {v.name: v for v in VERBS}
    out.write(json.dumps({"ready": True, "open_s": round(open_s, 3), "pid": os.getpid(),
                          "package_dir": str(Path(pkg.__file__).parent)}) + "\n")
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd.get("quit"):
            break
        verb, n = by_name[cmd["verb"]], int(cmd["calls"])
        gc.collect()
        times: list[int] = []
        err = shape = None
        if a.mode == "split":
            clock.start()
        t_all = time.perf_counter_ns()
        for _ in range(n):
            ctx.i += 1
            t = time.perf_counter_ns()
            try:
                shape = _fingerprint(verb.fn(ctx))
            except Exception as exc:  # a raising verb is recorded, never a crashed child
                if verb.expect and type(exc).__name__ == verb.expect:
                    shape = f"raised {verb.expect}"
                else:
                    err = f"{type(exc).__name__}: {str(exc)[:200]}"
            times.append(time.perf_counter_ns() - t)
        wall_ns = time.perf_counter_ns() - t_all
        split = clock.stop(n) if a.mode == "split" else {}
        reply: dict[str, Any] = {"verb": verb.name, "calls": n, "per_call_ms": [round(x / 1e6, 5) for x in times],
                                 "error": err, "shape": shape}
        if a.mode == "split":
            reply.update(wall_ms=round(wall_ns / 1e6, 4), sql_ms=round(split["sql_ms"], 4), statements=clock.statements,
                         top_python=split["top_python"])
        out.write(json.dumps(reply) + "\n")
    backend.close()
    return 0


# ------------------------------------------------------------------ the parent: clones, lock, interleaving, gate


class Arm:
    """One child process: a provider on a tree over its own fresh clone of the fixture."""

    def __init__(self, label: str, provider: str, tree: Path, fixture: Path, scratch: Path, sessions: dict[str, Any],
                 mode: str) -> None:
        self.label, self.provider, self.tree = label, provider, tree
        self.work = assert_outside_live_home(scratch / f"{label}-{mode}", "work dir")
        self.work.mkdir(parents=True)
        for name in (V2_FILES if provider == "v2" else ("state.db",)):
            src = fixture / ("v2" if provider == "v2" else "legacy") / name
            _clone(src, self.work / name)
            (self.work / name).chmod(0o644)
        env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
        env.update(HERMES_HOME=str(self.work), HERMES_SQLITE_V2_JOB_RUNNER="0", PYTHONHASHSEED="0")
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "child", "--tree", str(tree), "--provider", provider,
             "--work", str(self.work), "--sessions", json.dumps(sessions), "--mode", mode],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(scratch / f"{label}-{mode}.stderr", "w"),
            text=True, env=env, cwd=str(tree))
        ready = self._read()
        self.open_s, self.package_dir = ready["open_s"], ready["package_dir"]

    def _read(self) -> dict[str, Any]:
        line = self.proc.stdout.readline()
        if not line:
            raise SystemExit(f"FATAL: arm {self.label} died (see its .stderr in the scratch dir)")
        return json.loads(line)

    def run(self, verb: str, calls: int) -> dict[str, Any]:
        self.proc.stdin.write(json.dumps({"verb": verb, "calls": calls}) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"quit": True}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=60)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.proc.kill()


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def _calls_for(one_ms: float, target_ms: float = 60.0) -> int:
    """Calls per rep: enough for ``target_ms`` of work, at least 3, at most 200."""
    return max(3, min(200, math.ceil(target_ms / max(one_ms, 1e-3))))


def materialize_before(ref: str, scratch: Path) -> tuple[Path, str]:
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", ref], capture_output=True, text=True, check=True).stdout.strip()
    tree = scratch / f"before-{sha[:12]}"
    tree.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(REPO), "archive", sha], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(tree)], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        raise SystemExit(f"git archive {sha} failed")
    return tree, sha


def gate(before: list[float], after: list[float]) -> bool:
    """Gate C: fails only when after_median > before_median * 1.10 AND after_median > before_max."""
    return not (_median(after) > _median(before) * 1.10 and _median(after) > max(before))


def bench(args: argparse.Namespace) -> int:
    t_start = time.time()
    fixture = assert_outside_live_home(args.fixture, "fixture")
    manifest = json.loads((fixture / "MANIFEST.json").read_text())
    scratch_root = assert_outside_live_home(args.scratch or fixture / ".runs", "scratch")
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="bench22-", dir=scratch_root))
    verbs = [v for v in VERBS if not args.verbs or any(p in v.name for p in args.verbs.split(","))]
    sessions = _sample_sessions(fixture / "legacy" / "state.db")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=False).stdout.strip())
    lock_f = open(fixture / ".bench.lock", "a+")
    t_lock = time.time()
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    lock_wait_s = round(time.time() - t_lock, 1)
    arms: list[Arm] = []
    try:
        before_tree = before_sha = None
        if args.before_ref:
            before_tree, before_sha = materialize_before(args.before_ref, scratch)
        result: dict[str, Any] = {
            "fixture": str(fixture), "fixture_manifest_sha256": {k: v["sha256"] for k, v in manifest["outputs"].items()},
            "after": {"tree": str(REPO), "head": head, "dirty": dirty},
            "before": {"ref": args.before_ref, "sha": before_sha} if args.before_ref else None,
            "reps": args.reps, "sessions": sessions, "lock_wait_s": lock_wait_s, "verbs": {},
        }
        # ---- wall pass: zero statement observers, BEFORE/AFTER(/legacy) interleaved per verb, order rotated per rep
        labels = [("after", "v2", REPO), ("legacy", "legacy", REPO)]
        if before_tree:
            labels.insert(0, ("before", "v2", before_tree))
        arms = [Arm(lb, pv, tr, fixture, scratch, sessions, "wall") for lb, pv, tr in labels]
        result["open_s"] = {arm.label: arm.open_s for arm in arms}
        result["package_dir"] = {arm.label: arm.package_dir for arm in arms}
        for verb in verbs:
            vr: dict[str, Any] = {"attribute": verb.attribute, "package": verb.package, "write": verb.write}
            live = [arm for arm in arms if arm.provider in verb.providers]
            warm = {arm.label: arm.run(verb.name, 1) for arm in live}         # untimed warm-up, sizes the reps
            n = _calls_for(max(warm[arm.label]["per_call_ms"][0] for arm in live))
            reps: dict[str, list[float]] = {arm.label: [] for arm in live}
            errors: dict[str, Optional[str]] = {arm.label: warm[arm.label]["error"] for arm in live}
            shapes = {arm.label: warm[arm.label]["shape"] for arm in live}
            for arm in live:                                      # untimed rep: warm each clone's page cache
                errors[arm.label] = errors[arm.label] or arm.run(verb.name, n)["error"]
            for r in range(args.reps):
                order = live[r % len(live):] + live[:r % len(live)]
                for arm in order:
                    rep = arm.run(verb.name, n)
                    reps[arm.label].append(round(sum(rep["per_call_ms"]) / n, 5))
                    errors[arm.label] = errors[arm.label] or rep["error"]
            vr.update(calls_per_rep=n, rep_mean_ms=reps, errors=errors, shapes=shapes,
                      median_ms={k: round(_median(v), 5) for k, v in reps.items()})
            if "before" in reps:
                b, a = reps["before"], reps["after"]
                vr["delta_vs_before"] = round(_median(a) / _median(b) - 1, 4) if _median(b) > 0 else None
                vr["gate_ok"] = gate(b, a) and not (errors["after"] and not errors["before"])
                vr["shape_changed"] = shapes["before"] != shapes["after"]   # reported: a read's result shape moved
            if "legacy" in reps and _median(reps["legacy"]) > 0:
                vr["ratio_vs_legacy"] = round(_median(reps["after"]) / _median(reps["legacy"]), 3)
            result["verbs"][verb.name] = vr
            print(f"  {verb.name:52s} " + "  ".join(f"{k}={v:.4f}ms" for k, v in vr["median_ms"].items())
                  + (f"  d={vr['delta_vs_before']:+.1%}" if vr.get("delta_vs_before") is not None else "")
                  + ("" if vr.get("gate_ok", True) else "  REGRESS")
                  + ("  ERR " + str({k: e for k, e in errors.items() if e}) if any(errors.values()) else ""),
                  flush=True)
        for arm in arms:
            arm.close()
        arms = []
        wall_s = time.time() - t_start
        # ---- instrumented split pass: observers on, one rep per verb, separate processes and clones
        if not args.no_split:
            split_arms = [Arm(lb, pv, tr, fixture, scratch, sessions, "split") for lb, pv, tr in labels]
            arms = split_arms
            for verb in verbs:
                for arm in (x for x in split_arms if x.provider in verb.providers):
                    n = result["verbs"][verb.name]["calls_per_rep"]
                    arm.run(verb.name, n)                     # untimed: a fresh clone's page cache starts cold
                    rep = arm.run(verb.name, n)
                    result["verbs"][verb.name].setdefault("split", {})[arm.label] = {
                        "wall_ms_per_call": round(rep["wall_ms"] / n, 5), "sql_ms_per_call": round(rep["sql_ms"] / n, 5),
                        "python_ms_per_call": round((rep["wall_ms"] - rep["sql_ms"]) / n, 5),
                        "statements_per_call": round(rep["statements"] / n, 3), "top_python": rep["top_python"]}
            for arm in arms:
                arm.close()
            arms = []
    finally:
        for arm in arms:
            arm.close()
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()
        if not args.keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    regress = [k for k, v in result["verbs"].items() if v.get("gate_ok") is False]
    over5 = {k: v["delta_vs_before"] for k, v in result["verbs"].items()
             if v.get("delta_vs_before") is not None and abs(v["delta_vs_before"]) > 0.05}
    total_s = round(time.time() - t_start, 1)
    result.update(regressions=regress, deltas_over_5pct=over5, wall_pass_s=round(wall_s, 1), total_runtime_s=total_s,
                  attributes_covered=sorted({v.attribute for v in VERBS if v.attribute != "-"}),
                  packages_covered=sorted({v.package for v in VERBS}))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=1))
    if args.out_md:
        Path(args.out_md).write_text(render_md(result))
    print(f"total wall runtime: {total_s} s (wall pass {result['wall_pass_s']} s)")
    if args.before_ref:
        if regress:
            print(f"GATE_C_FAIL: {len(regress)} verb(s) regressed: {', '.join(regress)}")
            return 1 if args.fail_on_regress else 0
        print(f"GATE_C_OK ({len(result['verbs'])} verbs, {args.reps} interleaved reps, before {before_sha[:12]})")
    return 0


def render_md(r: dict[str, Any]) -> str:
    has_before = r["before"] is not None
    lines = [
        "# 22-repo benchmark: Real Python legacy `persistence/sqlite/` vs `persistence/sqlite_v2/`", "",
        f"**After:** `{r['after']['head']}`{' (+dirty)' if r['after']['dirty'] else ''}",
        f"**Before:** `{r['before']['sha']}` (`{r['before']['ref']}`)" if has_before else "**Before:** none (baseline map)",
        f"**Fixture:** `{r['fixture']}` (v2 state.db sha256 `{r['fixture_manifest_sha256']['v2/state.db'][:16]}...`)",
        f"**Reps:** {r['reps']} interleaved per verb, wall pass with zero statement observers; split pass separate",
        f"**Total wall runtime:** {r['total_runtime_s']} s (wall pass {r['wall_pass_s']} s)",
        "**Store open (s):** " + ", ".join(f"{k} {v}" for k, v in r["open_s"].items()),
        f"**Coverage:** {len(r['attributes_covered'])} capability attributes, packages {', '.join(r['packages_covered'])}",
        "",
    ]
    cols = (["before ms"] if has_before else []) + ["after ms", "legacy ms", "after/legacy"] + (
        ["delta", "gate"] if has_before else []) + ["v2 sql/py ms", "v2 stmts", "legacy sql/py ms", "legacy stmts", "notes"]
    lines += ["| verb | attribute | package | " + " | ".join(cols) + " |", "|" + "---|" * (3 + len(cols))]
    for name, v in r["verbs"].items():
        med, sp = v["median_ms"], v.get("split", {})
        cells = ([f"{med['before']:.4f}"] if has_before else []) + [
            f"{med['after']:.4f}", f"{med['legacy']:.4f}" if "legacy" in med else "-",
            f"{v['ratio_vs_legacy']:.2f}x" if "ratio_vs_legacy" in v else "-"]
        if has_before:
            cells += [f"{v['delta_vs_before']:+.1%}" if v.get("delta_vs_before") is not None else "-",
                      "ok" if v.get("gate_ok") else "**REGRESS**"]
        for lb in ("after", "legacy"):
            s = sp.get(lb)
            cells += ([f"{s['sql_ms_per_call']:.3f}/{s['python_ms_per_call']:.3f}", f"{s['statements_per_call']:g}"]
                      if s else ["-", "-"])
        errs = {k: e for k, e in v["errors"].items() if e}
        notes = [f"{k}: {e}" for k, e in errs.items()] + (["result shape changed vs before"] if v.get("shape_changed")
                                                            else [])
        notes += [f"expected {s.split(' ', 1)[1]} (not-found path)"] if (s := v["shapes"].get("after") or "").startswith(
            "raised ") else []
        cells.append("; ".join(notes).replace("|", "/"))
        lines.append(f"| {name} | {v['attribute']} | {v['package']} | " + " | ".join(cells) + " |")
    worst = sorted((v for v in r["verbs"].items() if v[1].get("ratio_vs_legacy") and v[1].get("split", {}).get("after")),
                   key=lambda kv: -kv[1]["ratio_vs_legacy"])[:12]
    if worst:
        lines += ["", "## sqlite-v2 Python hotspots (split pass, own ms per call), the 12 verbs furthest behind legacy", "",
                  "`builtins.next` over a cursor is mostly SQLite stepping rows the Python side iterates.", ""]
        for name, v in worst:
            top = "; ".join(f"`{label}` {ms:g}" for label, ms in v["split"]["after"]["top_python"])
            lines.append(f"- **{name}** ({v['ratio_vs_legacy']:.1f}x legacy): {top}")
    if has_before:
        lines += ["", f"**Regressions (Gate C):** {', '.join(r['regressions']) or 'none'}",
                  "**Deltas over 5%:** " + (", ".join(f"{k} {d:+.1%}" for k, d in r["deltas_over_5pct"].items()) or "none")]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if argv[:1] == ["child"]:
        return child(argv[1:])
    if argv[:1] == ["build-fixture"]:
        bf = argparse.ArgumentParser(prog="bench_22repos.py build-fixture")
        bf.add_argument("--snapshot", required=True, type=Path)
        bf.add_argument("--fixture", required=True, type=Path)
        bf.add_argument("--sha256")
        bf.add_argument("--accept-staged", action="store_true",
                        help="when migrate-store's post-migration checks refuse the switch, take its staged files")
        a = bf.parse_args(argv[1:])
        print(json.dumps(build_fixture(a.snapshot, a.fixture, a.sha256, a.accept_staged), indent=1))
        return 0
    ap = argparse.ArgumentParser(prog="bench_22repos.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--fixture", required=True, type=Path)
    ap.add_argument("--before-ref", default=None, help="git ref of the BEFORE tree (interleaved Gate C run)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--fail-on-regress", action="store_true")
    ap.add_argument("--out-json")
    ap.add_argument("--out-md")
    ap.add_argument("--verbs", default="", help="comma-separated substrings selecting verbs (default: all)")
    ap.add_argument("--no-split", action="store_true", help="skip the instrumented SQL-vs-Python split pass")
    ap.add_argument("--scratch", type=Path, default=None,
                    help="where the clones and the before-tree go (default <fixture>/.runs: same volume, so cp -c clones)")
    ap.add_argument("--keep-scratch", action="store_true")
    return bench(ap.parse_args(argv))


# ------------------------------------------------------------------ the benchmark's own proofs (pytest this file)


def test_gate_c_fails_only_past_both_bounds():
    before = [1.0, 1.0, 1.0, 1.0, 1.2]
    assert gate(before, [1.1, 1.1, 1.1, 1.1, 1.1])           # within 10% of the median
    assert gate(before, [1.15, 1.15, 1.15, 1.15, 1.15])      # over 10% but under before_max: jitter, not a regression
    assert not gate(before, [1.25, 1.25, 1.25, 1.25, 1.25])  # over both bounds
    assert gate([0.03] * 5, [0.031] * 5) and not gate([150.0] * 5, [170.0] * 5)


def test_the_live_home_is_refused_everywhere(tmp_path: Path):
    import pytest

    live = (tmp_path / "home" / ".hermes").resolve()          # the suite's I/O guard forbids touching the real one
    (live / "cache").mkdir(parents=True)
    (tmp_path / "link").symlink_to(live / "cache")
    for bad in (live, live / "state.db", live / "cache" / "scratch" / "x", tmp_path / "link" / "x"):
        with pytest.raises(SystemExit, match="live Hermes home"):
            assert_outside_live_home(bad, "x", live=live)
    assert assert_outside_live_home(tmp_path / "work", "x", live=live) == (tmp_path / "work").resolve()


def test_reps_are_sized_from_the_warm_call():
    assert (_calls_for(0.01), _calls_for(1.0), _calls_for(150.0)) == (200, 60, 3)


def test_the_catalog_covers_every_capability_attribute_and_package():
    from persistence.sqlite_v2._backend import CAPABILITY_ATTRIBUTES

    assert {v.attribute for v in VERBS if v.attribute != "-"} == set(CAPABILITY_ATTRIBUTES)
    assert {v.package for v in VERBS} == set(PACKAGES)
    assert len({v.name for v in VERBS}) == len(VERBS)


def _tiny_fixture(root: Path) -> Path:
    """Both providers' stores holding the same 5 sessions (3 of 12 messages, 2 of 2), and a manifest."""
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession

    fixture = root / "fixture"
    for provider in ("legacy", "v2"):
        d = fixture / provider
        d.mkdir(parents=True)
        os.environ["HERMES_HOME"] = str(d)
        backend, store = _open_store(provider, d)
        for k, n in enumerate((12, 12, 12, 2, 2)):
            store.sessions.create(NewSession(f"s{k}", "cli"))
            store.messages.append_batch(f"s{k}", [NewMessage("user" if j % 2 == 0 else "assistant", f"sqlite row {j}")
                                                  for j in range(n)])
        backend.close()
    outputs = {f"{p}/{n}": {"sha256": "-"} for p, names in (("legacy", ("state.db",)), ("v2", V2_FILES)) for n in names}
    (fixture / "MANIFEST.json").write_text(json.dumps({"outputs": outputs}))
    return fixture


def test_a_run_drives_both_providers_and_writes_its_reports(tmp_path: Path, monkeypatch):
    """End to end on a tiny fixture: every selected verb runs on sqlite-v2 and legacy in their own children, the
    wall children attach no observer, the split pass counts statements, and the reports name the runtime."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fixture = _tiny_fixture(tmp_path)
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    rc = main(["--fixture", str(fixture), "--reps", "2", "--verbs", "sessions.get,messages.append,state_meta.set,"
               "migrate.status", "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    r = json.loads(out_json.read_text())
    assert set(r["verbs"]) == {"sessions.get", "sessions.get+totals", "sessions.get_title", "messages.append(bench)",
                               "state_meta.set", "migrate.status"}
    for name, v in r["verbs"].items():
        assert v["errors"] == {k: None for k in v["errors"]}, (name, v["errors"])
        assert set(v["median_ms"]) == ({"after"} if name == "migrate.status" else {"after", "legacy"})
        assert all(len(reps) == 2 for reps in v["rep_mean_ms"].values())
        assert v["split"]["after"]["statements_per_call"] > 0 or name == "migrate.status"
    assert r["total_runtime_s"] > 0 and "Total wall runtime" in out_md.read_text()
    assert not list((fixture / ".runs").iterdir())                # the run's clones are removed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
