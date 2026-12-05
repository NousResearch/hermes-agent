"""Fresh-process, three-store read-back for the routing family's durability tests.

The bug class this family treats is crash-and-reimport ACROSS processes: an in-process
assert sees the module caches, handle caches and in-memory index that a production
restart does not have. Every test riding this helper therefore ends the same way — a
FRESH INTERPRETER reads the three stores a route lives in: the ``gateway_routing``
table (DB), the routing index a fresh ``SessionStore._ensure_loaded()`` publishes —
which is exactly where the legacy ``sessions.json`` import runs (memory) — and the
``sessions.json`` mirror itself (w3-10's D7 acceptance form). Recorder asserts
(traced statements, call counters) accompany those reads but never replace them.

Also here, because two suites would otherwise keep near-copies (w1-30's lesson): the
GC chunk interrupter, and the ``GatewaySessionWatchersMixin`` housekeeping harness with
a call-counting store proxy — the watcher's GC leg is pinned against a real store, so
its cadence is observable in the read-back, not only in the counter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from persistence.authority.vocabulary import GC_BATCH_ROWS

_MARKER = "__HERMES_DURABLE_READBACK__ "
_ROOT = str(Path(__file__).resolve().parents[2])

# The mode lives in the child so the read really crosses a process boundary: nothing
# here can see the test process's caches, handle cache, or the GC's in-memory state.
_DRIVER = r'''
import json, os, sqlite3
from pathlib import Path

spec = json.loads(os.environ["HERMES_DURABLE_SPEC"])
out = {}

if spec["mode"] == "routing_rows":
    conn = sqlite3.connect(spec["db_path"])
    try:
        out["rows"] = [list(r) for r in conn.execute(
            "SELECT scope, session_key, entry_json, updated_at FROM gateway_routing "
            "ORDER BY scope, session_key")]
    finally:
        conn.close()
else:
    if spec["mode"] == "session_store":
        os.environ["HERMES_HOME"] = spec["home"]
        import hermes_constants
        home = Path(spec["home"])
        hermes_constants.get_hermes_home = lambda *a, **k: home
        hermes_constants.get_default_hermes_root = lambda *a, **k: home
    from persistence_assembly import open_persistence, profile_scope
    if spec["mode"] == "repo_gc":
        db = open_persistence(profile_scope(home=Path(spec["db_path"]).parent), eager=True)
        passes = []
        for _ in range(spec["passes"]):
            o = db.routing.gc_orphan_routing_entries(
                horizon_s=spec["horizon_s"], batch_rows=spec["batch_rows"])
            passes.append({"scanned": o.scanned, "deleted": o.deleted,
                           "kept_live": o.kept_live, "kept_recent": o.kept_recent,
                           "kept_namespace": o.kept_namespace, "chunks": o.chunks})
        out["passes"] = passes
        conn = sqlite3.connect(spec["db_path"])
        try:
            out["rows"] = [list(r) for r in conn.execute(
                "SELECT scope, session_key, entry_json, updated_at FROM gateway_routing "
                "ORDER BY scope, session_key")]
            conn.close()
        finally:
            db.close()
    else:
        from gateway.config import GatewayConfig
        from gateway.session import SessionStore
        store = SessionStore(sessions_dir=Path(spec["sessions_dir"]), config=GatewayConfig())
        out["gc_passes"] = []
        if spec.get("load", True):
            store._ensure_loaded()
            out["memory_after_load"] = {k: e.session_id for k, e in store._entries.items()}
        for _ in range(spec.get("gc_passes", 0)):
            out["gc_passes"].append(store.gc_orphan_routes(
                horizon_s=spec["horizon_s"], batch_rows=spec["batch_rows"]))
        if spec.get("rewrite"):
            store._save_entries()
        out["memory"] = {k: e.session_id for k, e in store._entries.items()}
        try:
            durable = store._routing_persistence.routing.load_routing_entries(
                routing_scope=spec.get("routing_scope") or store._routing_scope())
            out["db"] = {k: json.loads(v).get("session_id") for k, v in durable.items()}
        finally:
            store.close_all_db_handles()
        mirror = Path(spec["sessions_dir"]) / "sessions.json"
        out["mirror"] = {}
        if mirror.exists():
            data = json.loads(mirror.read_text(encoding="utf-8"))
            out["mirror"] = {k: (v.get("session_id") if isinstance(v, dict) else None)
                             for k, v in data.items() if not k.startswith("_")}

print(spec["marker"] + json.dumps(out))
'''


def _spawn(spec: dict) -> dict:
    env = os.environ.copy()
    env["HERMES_DURABLE_SPEC"] = json.dumps({**spec, "marker": _MARKER})
    extra = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([_ROOT, *extra]))
    proc = subprocess.run([sys.executable, "-c", _DRIVER], env=env, cwd=_ROOT, check=False,
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise AssertionError(
            f"fresh-process read-back died (rc {proc.returncode})\n"
            f"--- stdout (tail) ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr (tail) ---\n{proc.stderr[-4000:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARKER):
            return json.loads(line[len(_MARKER):])
    raise AssertionError(
        f"fresh-process read-back printed no result line\n"
        f"--- stdout (tail) ---\n{proc.stdout[-4000:]}\n"
        f"--- stderr (tail) ---\n{proc.stderr[-4000:]}")


def fresh_process_routing_rows(db_path) -> list[tuple]:
    """Every ``gateway_routing`` row as ``(scope, session_key, entry_json, updated_at)``,
    read by a fresh interpreter over stdlib sqlite — the durable store, nothing cached."""
    return [tuple(r) for r in _spawn({"mode": "routing_rows", "db_path": str(db_path)})["rows"]]


def fresh_process_repo_gc(db_path, *, passes: int, horizon_s: float, batch_rows: int) -> dict:
    """Run ``passes`` GC passes over one store from a fresh interpreter (probe-less: the
    store's own verdict on its durable contents) and read the table back; returns
    ``{"passes": [outcome counters...], "rows": [...]}``."""
    return _spawn({"mode": "repo_gc", "db_path": str(db_path),
                   "passes": passes, "horizon_s": horizon_s, "batch_rows": batch_rows})


def fresh_process_read_back(home, sessions_dir, *, gc_passes: int = 0, horizon_s: float = 3600.0,
                            batch_rows: int = GC_BATCH_ROWS, rewrite: bool = False,
                            routing_scope: str = "", load: bool = True) -> dict:
    """The D7 form: a fresh interpreter loads the routing index (the legacy import runs),
    optionally runs ``gc_passes`` ``SessionStore.gc_orphan_routes`` passes and a snapshot
    rewrite, then reads all three stores. Returns ``memory_after_load``, ``memory``,
    ``db``, ``mirror`` (key -> session id maps) and ``gc_passes`` (the receipts).

    ``load=False`` skips the boot entirely: the fresh process reads the stores exactly as
    the previous process LEFT them, before any import-refusal or save could repair a
    retired route behind the pass's back."""
    return _spawn({"mode": "session_store", "home": str(home), "load": load,
                   "sessions_dir": str(sessions_dir), "gc_passes": gc_passes,
                   "horizon_s": horizon_s, "batch_rows": batch_rows, "rewrite": rewrite,
                   "routing_scope": routing_scope})


class ChunkTimeout(Exception):
    """The writer-mutex timeout of the convoy repro, raised at the chunk boundary."""


class ChunkInterrupt:
    """Dies inside the Nth GC chunk transaction. ``_execute_write`` owns the commit, so a
    chunk that never began leaves neither its delete nor its marker behind."""

    def __init__(self, store, fail_nth: int) -> None:
        self._holder = store.routing._store.holder()
        self._real = self._holder._execute_write
        self._fail_nth = fail_nth
        self.chunks = 0

    def __enter__(self):
        def _counting(fn, **kwargs):
            self.chunks += 1
            if self.chunks == self._fail_nth:
                raise ChunkTimeout(f"chunk {self.chunks} died")
            return self._real(fn, **kwargs)
        self._holder._execute_write = _counting
        return self

    def __exit__(self, *_exc):
        self._holder._execute_write = self._real
        return False


class RaisingStore:
    def gc_orphan_routes(self, **_kwargs):
        raise TypeError("'function' object is not iterable")


class CountingStore:
    """Transparent proxy over the real store counting the GC verb's calls: the watcher
    leg's pass count reads here while its EFFECTS are checked in the fresh-process
    read-back (a counter alone is the recorder-only assert this family retires)."""

    def __init__(self, store=None, *, deleted=None):
        self._store = store
        self.deleted = deleted
        self.calls = 0

    def gc_orphan_routes(self, **kwargs):
        self.calls += 1
        if self.deleted is not None:
            return self.deleted
        assert self._store is not None  # a proxy is either a stub (deleted=) or a wrapper (store)
        return self._store.gc_orphan_routes(**kwargs)

    def __getattr__(self, name):
        return getattr(self._store, name)


def housekeeping_runner(session_store):
    """Minimal ``GatewayRunner`` for one ``_session_housekeeping`` call: the GC block's own
    attributes, with the cache sweeps the same housekeeping pass runs stubbed to no-ops and
    the prune silenced (``session_store_max_age_days`` unset reads 0)."""
    from gateway.run_watchers import GatewaySessionWatchersMixin

    class _Runner(GatewaySessionWatchersMixin):
        def __init__(self):
            self.session_store = session_store
            self.config = SimpleNamespace()

        def _sweep_idle_cached_agents(self):
            return 0

        async def _compact_idle_sessions_before_cache_expiry(self):
            return None

        def _sweep_agent_cache_under_pressure(self):
            return None

    return _Runner()


def make_store(tmp_path, monkeypatch):
    """A ``SessionStore`` over the test's launch root — the shape the gateway e2e uses
    (patched BEFORE construction, because ``__init__`` captures the routing home). The
    ambient default DB is pinned to the same file: without a named-profile multiplex the
    store writes session rows through ``_default_db_path()``, and the three-store claim
    of this family presumes one store answering for both rows and routes."""
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    return SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())


def seed_route(store, key: str, session_id: str, *, updated_at: float, proto: dict) -> None:
    """One routing row through the store API with a chosen ``updated_at`` (the age gate
    keys on it), carrying a full ``SessionEntry`` dict shape so the loader publishes it.

    The bytes go through one ``SessionEntry`` round-trip first: the snapshot save a boot
    performs rewrites (and re-stamps ``updated_at`` on) every row whose stored JSON
    differs from what the loader re-publishes, and a hand-assembled dict is not byte-
    stable across that round trip. Seeding the production shape is what lets a test age
    rows by hand at all — otherwise the next load's save quietly makes them young and
    the GC horizon protects them."""
    from gateway.session import SessionEntry
    entry_json = json.dumps(SessionEntry.from_dict(
        {**proto, "session_key": key, "session_id": session_id, "origin": None}).to_dict())
    from tests.helpers.routing import conn
    db = store._routing_persistence
    db.routing.upsert_routing_entry(key, entry_json, routing_scope=store._routing_scope())
    # conn() speaks the storage-interface handle; the SessionStore is only the caller.
    with conn(db) as raw:
        raw.execute("UPDATE gateway_routing SET updated_at = ? WHERE session_key = ?",
                    (updated_at, key))


def add_to_mirror(sessions_dir, key: str, session_id: str, proto: dict) -> None:
    """Put one route into the sessions.json mirror (the pre-strip shape a GC'd or fenced
    route must never come back from)."""
    sessions_json = Path(sessions_dir) / "sessions.json"
    mirror = json.loads(sessions_json.read_text(encoding="utf-8"))
    mirror[key] = {**proto, "session_key": key, "session_id": session_id}
    sessions_json.write_text(json.dumps(mirror), encoding="utf-8")
