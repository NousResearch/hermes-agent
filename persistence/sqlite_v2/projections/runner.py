"""The sqlite-v2 job runner: the off-path work of one store, run by one process at a time (DESIGN.md sections 1.3, 1.8,
5 and 7).

Election: every writable process of a store runs a ``JobRunner``; the job lease in ``projection_state`` (``job_holder``,
``job_expires_at``) elects the one that works. A runner holds the lease for :data:`LEASE_S` and renews it every
:data:`RENEW_S`; a lease its holder stopped renewing is taken over once it expires, and a stopping runner releases it.

Jobs, each run only while the lease is held, each at its own cadence:

- ``checkpoint`` (1 s): the holder's ``Checkpointer``: PASSIVE past 4 MiB of WAL, one RESTART with a 20 ms wait past
  16 MiB once the copy is complete, and the 256 MiB WAL-size alert.
- ``rollup`` (checked every 1 s): ``rollup.fold_now`` every :data:`FOLD_EVERY_S`, or sooner once the message tail past
  the fold watermark passes :data:`FOLD_TAIL_ENTRIES`; ``rollup.reconcile_now`` (drift logged and corrected) every
  :data:`RECONCILE_EVERY_S` after the last one (``rollup_state.full_at``, so a restart keeps the cadence).
- ``vacuum`` (60 s): ``PRAGMA incremental_vacuum`` on a file whose free pages pass 10 percent of its pages, in steps of
  :data:`VACUUM_STEP_PAGES` with a gap after each step (the files are created ``auto_vacuum = INCREMENTAL``).
- ``payload_gc`` (``JobRunner.payload_gc``, 24 h): payloads whose ``created_at`` is older than
  :data:`PAYLOAD_GC_AGE_S` plus ``_payloads.REFRESH_AFTER_S`` and that no part, turn, run or run receipt names are deleted
  in batches of :data:`PAYLOAD_GC_BATCH`, liveness read inside the payloads.db write transaction and the age re-checked
  by the delete. Payload writers refresh ``created_at`` on sha256 conflict only once the stamp is ``REFRESH_AFTER_S``
  old, so the added margin keeps the full :data:`PAYLOAD_GC_AGE_S` of grace after a body's last spill.
- ``search_feed`` (1 s, up to 4 batches per tick), ``search_purge`` (1 s), ``search_merge`` (10 s, ``merge(-500)``),
  and any additional job registered with :func:`register_job`.

The runner does its work on a holder of its own, opened when its first job comes due: its statements never count toward
a caller's holder and its transactions never queue behind the caller's in-process locks (SQLite's file locks order the
two). ``start_for`` is the open hook every writable holder runs: it starts one runner per store per process and stops it
when the last holder of the store closes; ``HERMES_SQLITE_V2_JOB_RUNNER=0`` turns the hook off.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .. import sql_registry
from .._holder import StoreHolder, new_ulid, register_close_hook, register_open_hook
from ..conversation._payloads import REFRESH_AFTER_S
from . import rollup

__all__ = [
    "FOLD_EVERY_S", "FOLD_TAIL_ENTRIES", "LEASE_S", "RECONCILE_EVERY_S", "RENEW_S", "Job", "JobRunner", "register_job",
    "running", "start_for", "stop_for", "unregister_job",
]

logger = logging.getLogger("hermes_state")

TICK_S = 1.0
START_DELAY_S = 5.0
STOP_WAIT_S = 10.0
LEASE_S = 30.0
RENEW_S = 10.0
FOLD_EVERY_S = 300.0
FOLD_TAIL_ENTRIES = 5000
RECONCILE_EVERY_S = 6 * 3600.0
VACUUM_EVERY_S = 60.0
VACUUM_FREE_RATIO = 0.10
VACUUM_STEP_PAGES = 2000
GAP_S = 0.1
PAYLOAD_GC_EVERY_S = 24 * 3600.0
PAYLOAD_GC_AGE_S = 7 * 24 * 3600.0
PAYLOAD_GC_BATCH = 500
ENV_SWITCH = "HERMES_SQLITE_V2_JOB_RUNNER"

# ------------------------------------------------------------------ statements

_LEASE_READ = sql_registry.declare(
    "runner.lease.read", "maintenance",
    "SELECT job_holder, job_expires_at FROM pj.projection_state WHERE singleton = 1",
)
_LEASE_TAKE = sql_registry.declare(
    "runner.lease.take", "maintenance",
    """UPDATE projection_state SET job_holder = ?1, job_expires_at = ?2
    WHERE singleton = 1 AND (job_holder IS NULL OR job_holder = ?1 OR job_expires_at IS NULL OR job_expires_at < ?3)""",
)
from .search_feeder import _LEASE_RELEASE
_GC_CANDIDATES = sql_registry.declare(
    "runner.payload_gc.candidates", "maintenance",
    "SELECT sha256 FROM pl.payloads WHERE sha256 > ?1 AND created_at < ?2 ORDER BY sha256 LIMIT ?3 + 0",
)
_GC_RESULTS = sql_registry.declare(
    "runner.payload_gc.results", "maintenance",
    """SELECT result_sha256 FROM turns WHERE result_sha256 IS NOT NULL
    UNION SELECT result_sha256 FROM runs WHERE result_sha256 IS NOT NULL
    UNION SELECT result_sha256 FROM run_receipts WHERE result_sha256 IS NOT NULL""",
    reason="the daily payload GC reads the result bodies turns, runs and run receipts name once per pass (no index "
           "names them: the inline result is the common case); the UNION dedupes them",
    expect="SCAN turns",
)
_GC_PARTS = sql_registry.declare(
    "runner.payload_gc.parts", "maintenance",
    """SELECT j.value FROM json_each(?1) j
    WHERE EXISTS (SELECT 1 FROM parts p INDEXED BY parts_blob WHERE p.blob_sha256 = j.value)""",
    reason="one row per candidate of the batch (the JSON array, at most PAYLOAD_GC_BATCH), each a parts_blob probe",
    expect="SCAN j",
)
_GC_DELETE = sql_registry.declare(
    "runner.payload_gc.delete", "maintenance",
    "DELETE FROM payloads WHERE sha256 IN (SELECT value FROM json_each(?1)) AND created_at < ?2",
    reason="the dead payloads of one batch (a JSON array), each by primary key",
    expect="SCAN json_each",
)

# ------------------------------------------------------------------ jobs


@dataclass(frozen=True)
class Job:
    """One periodic job: ``run(holder)`` every ``every_s`` seconds while the lease is held, first ``first_s`` seconds
    after the runner first holds the lease."""

    name: str
    run: Callable[[StoreHolder], Any]
    every_s: float
    first_s: float = 0.0


_jobs_lock = threading.Lock()
_extra_jobs: dict[str, Job] = {}


def register_job(name: str, run: Callable[[StoreHolder], Any], *, every_s: float, first_s: float = 0.0) -> None:
    """Run ``run(holder)`` in every store's job runner every ``every_s`` seconds (the search feeder, the postings purge);
    registering a name again replaces its job."""
    if every_s <= 0:
        raise ValueError("a job runs at a positive cadence")
    with _jobs_lock:
        _extra_jobs[name] = Job(name, run, float(every_s), float(first_s))


def unregister_job(name: str) -> None:
    with _jobs_lock:
        _extra_jobs.pop(name, None)


class JobRunner:
    """The job runner of one store (see the module docstring). ``tick`` is one pass: take or renew the lease, then run
    each job that is due; ``run`` makes passes until its stop event is set."""

    def __init__(self, holder: StoreHolder, *, owner: Optional[str] = None) -> None:
        self.holder = holder
        self.owner = owner or f"{socket.gethostname()}:{os.getpid()}:{new_ulid()}"
        self._held_until = 0.0
        self._due: dict[str, float] = {}
        self._last_fold: Optional[float] = None
        self._since: Optional[float] = None
        self._gc_cursor = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.errors: dict[str, str] = {}

    # ---------------- the lease

    def _lease(self, now: float) -> bool:
        if now < self._held_until - (LEASE_S - RENEW_S):
            return True
        if self._held_until <= now:
            with self.holder.read() as conn:
                owner, expires = conn.execute(_LEASE_READ).fetchone()
            if owner not in (None, self.owner) and expires is not None and expires >= now:
                return False
        until = now + LEASE_S
        taken = self.holder.write(lambda conn: conn.execute(_LEASE_TAKE, (self.owner, until, now)).rowcount,
                                  file="projections", patience_s=0.5)
        self._held_until = until if taken else 0.0
        return bool(taken)

    def release(self) -> None:
        """Give the lease up (another process's runner takes over at once)."""
        if self._held_until:
            self._held_until = 0.0
            self.holder.write(lambda conn: conn.execute(_LEASE_RELEASE, (self.owner,)), file="projections",
                              patience_s=0.5)

    # ---------------- the jobs

    def jobs(self) -> list[Job]:
        from . import search_feeder, search_purge

        with _jobs_lock:
            extra = list(_extra_jobs.values())
        return [
            Job("checkpoint", self._checkpoint, TICK_S),
            Job("search_feed", self._search_feed, TICK_S),
            Job("search_purge", search_purge.drain_purge, TICK_S),
            Job("search_merge", search_feeder.merge, 10.0, 10.0),
            Job("rollup", self._rollup, TICK_S),
            Job("vacuum", self._vacuum, VACUUM_EVERY_S, VACUUM_EVERY_S),
            Job("payload_gc", self.payload_gc, PAYLOAD_GC_EVERY_S, PAYLOAD_GC_EVERY_S),
            *extra,
        ]

    def _search_feed(self, holder: StoreHolder) -> int:
        from . import search_feeder

        total = 0
        for _ in range(4):
            if not self.keep():
                break
            step = search_feeder.feed_batch(holder)
            if not step:
                break
            total += step
        return total

    def keep(self) -> bool:
        """Whether this runner still holds the lease (renewing it when due): long jobs ask between batches."""
        return not self._stop.is_set() and self._lease(time.time())

    def tick(self, now: Optional[float] = None) -> dict[str, Any]:
        """One pass: the lease, then every due job, the lease renewed before each. Returns ``{job: result}`` of the
        jobs that ran (empty while another runner holds the lease); a failing job is logged, recorded in ``errors`` and
        retried at its next turn."""
        now = time.time() if now is None else now
        if not self._lease(now):
            self._due.clear()
            return {}
        if self._since is None:
            self._since = now
        out: dict[str, Any] = {}
        for job in self.jobs():
            due = self._due.setdefault(job.name, now + job.first_s)
            if now < due or self._stop.is_set():
                continue
            if out and not self._lease(max(now, time.time())):
                break
            self._due[job.name] = now + job.every_s
            try:
                out[job.name] = job.run(self.holder)
                self.errors.pop(job.name, None)
            except Exception as exc:  # health: allow BLE001 -- one job's failure never stops the others
                self.errors[job.name] = repr(exc)
                logger.warning("sqlite-v2 job %s failed on %s", job.name, self.holder.db_path, exc_info=True)
        return out

    def _checkpoint(self, holder: StoreHolder) -> Any:
        return holder.checkpointer.tick()

    def _rollup(self, holder: StoreHolder) -> Optional[dict[str, Any]]:
        tail, folded_at, full_at = rollup.tail_entries(holder)
        now = time.time()
        if self._last_fold is None:
            self._last_fold = now                 # the first fold waits a cadence, or the tail bound
        out: dict[str, Any] = {}
        if tail >= FOLD_TAIL_ENTRIES or now - self._last_fold >= FOLD_EVERY_S:
            out["folded"] = rollup.fold_now(holder)
            self._last_fold = now
            folded_at = folded_at or now
        if folded_at and now - (full_at or self._since or now) >= RECONCILE_EVERY_S:
            out["reconciled"] = rollup.reconcile_now(holder, keep=self.keep)
        return out or None

    def _vacuum(self, holder: StoreHolder) -> dict[str, int]:
        freed: dict[str, int] = {}
        for key in ("state", "projections", "payloads"):
            while self.keep():
                def step(conn: Any) -> int:
                    pages = conn.execute("PRAGMA page_count").fetchone()[0]
                    free = conn.execute("PRAGMA freelist_count").fetchone()[0]
                    if not pages or free <= pages * VACUUM_FREE_RATIO:
                        return 0
                    conn.execute(f"PRAGMA incremental_vacuum({VACUUM_STEP_PAGES})").fetchall()
                    return free - conn.execute("PRAGMA freelist_count").fetchone()[0]
                done = holder.write(step, file=key, patience_s=0.5)
                if not done:
                    break
                freed[key] = freed.get(key, 0) + done
                self._stop.wait(GAP_S)
        return freed

    def payload_gc(self, holder: StoreHolder) -> int:
        cutoff = time.time() - PAYLOAD_GC_AGE_S - REFRESH_AFTER_S
        deleted = 0
        while self.keep():
            with holder.read() as conn:
                batch = [sha for (sha,) in conn.execute(_GC_CANDIDATES, (self._gc_cursor, cutoff, PAYLOAD_GC_BATCH))]
            if not batch:
                self._gc_cursor = ""
                break
            self._gc_cursor = batch[-1]

            def sweep(conn: Any, batch: list[str] = batch) -> int:
                # Inside the payloads.db write transaction: a writer naming a payload commits it first, behind this lock.
                with holder.read(snapshot=True) as rd:
                    named = {sha for (sha,) in rd.execute(_GC_RESULTS)}
                    named |= {sha for (sha,) in rd.execute(_GC_PARTS, (json.dumps(batch),))}
                dead = [sha for sha in batch if sha not in named]
                return conn.execute(_GC_DELETE, (json.dumps(dead), cutoff)).rowcount if dead else 0
            deleted += holder.write(sweep, file="payloads")
            self._stop.wait(GAP_S)
        return deleted

    def run(self, stop: threading.Event) -> None:
        """Run a pass every :data:`TICK_S` until ``stop`` is set, then release the lease."""
        try:
            while not stop.is_set():
                try:
                    self.tick()
                except Exception:  # health: allow BLE001 -- the lease write failing (a locked store) is retried
                    self._held_until = 0.0
                    logger.warning("sqlite-v2 job runner pass failed on %s", self.holder.db_path, exc_info=True)
                stop.wait(TICK_S)
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop between steps (a job in flight finishes its step) and release the lease."""
        self._stop.set()
        try:
            self.release()
        except Exception:  # health: allow BLE001 -- an unreleased lease expires after LEASE_S
            logger.debug("sqlite-v2 job lease release failed on %s", self.holder.db_path, exc_info=True)


# ------------------------------------------------------------------ one runner per store per process


class _Background:
    """The background runner of one store: a daemon thread that opens the runner's own holder when its first pass
    comes due and closes it when stopped."""

    def __init__(self, path: Path, delay_s: float) -> None:
        self.path = path
        self.users = 1
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._in_tick = threading.Lock()
        self._runner: Optional[JobRunner] = None
        self._thread = threading.Thread(target=self._loop, args=(delay_s,), name="sqlite-v2-jobs", daemon=True)
        self._thread.start()

    def _loop(self, delay_s: float) -> None:
        if self._stop.wait(delay_s) or not self.path.exists():
            return
        try:
            holder = _open_own(self.path)
        except Exception:  # health: allow BLE001 -- a store that will not open has no off-path work to run
            logger.warning("sqlite-v2 job runner could not open %s", self.path, exc_info=True)
            return
        try:
            self._runner = JobRunner(holder)
            while not self._stop.is_set():
                if self._paused.is_set():
                    self._stop.wait(0.05)
                    continue
                with self._in_tick:
                    if not self._paused.is_set() and not self._stop.is_set():
                        try:
                            self._runner.tick()
                        except Exception:  # health: allow BLE001 -- retried on next tick
                            self._runner._held_until = 0.0
                            logger.warning("sqlite-v2 job runner pass failed on %s", self.path, exc_info=True)
                self._stop.wait(TICK_S)
        finally:
            if self._runner is not None:
                self._runner.stop()
            holder.close()

    def pause(self) -> None:
        """Pause the runner between steps and release its projections lease so an explicit rebuild can run."""
        self._paused.set()
        if self._runner is not None:
            self._runner._stop.set()
        with self._in_tick:
            if self._runner is not None:
                try:
                    self._runner.release()
                except Exception:  # health: allow BLE001,S110 -- best-effort: a lease not released here expires by itself
                    pass

    def resume(self) -> None:
        if self._runner is not None and not self._stop.is_set():
            self._runner._stop.clear()
        self._paused.clear()

    def stop(self, wait_s: float = STOP_WAIT_S) -> None:
        self._stop.set()
        if self._runner is not None:
            self._runner._stop.set()
        self._thread.join(wait_s)


_own = threading.local()
_lock = threading.Lock()
_background: dict[Path, _Background] = {}
_runner_holders: set[int] = set()


def _open_own(path: Path) -> StoreHolder:
    _own.opening = True
    try:
        holder = StoreHolder(path)
    finally:
        _own.opening = False
    with _lock:
        _runner_holders.add(id(holder))
    return holder


def _key(holder: StoreHolder) -> Path:
    try:
        return holder.db_path.resolve()
    except OSError:
        return holder.db_path


from contextlib import contextmanager
from typing import Iterator


@contextmanager
def pause_for_rebuild(db_path: Path) -> Iterator[None]:
    """Pause the in-process background runner for ``db_path`` and release its lease for the duration of a rebuild."""
    try:
        key = db_path.resolve()
    except OSError:
        key = db_path
    with _lock:
        bg = _background.get(key)
    if bg is None:
        yield
        return
    bg.pause()
    try:
        yield
    finally:
        bg.resume()


def _enabled() -> bool:
    return os.environ.get(ENV_SWITCH, "1").strip().lower() not in ("0", "false", "no", "off")


def start_for(holder: StoreHolder, *, delay_s: Optional[float] = None) -> None:
    """The open hook: count ``holder`` as a user of its store and start the store's background runner if none runs
    (its first pass after ``delay_s``, :data:`START_DELAY_S` by default)."""
    if getattr(_own, "opening", False) or holder.read_only or not _enabled():
        return
    key = _key(holder)
    with _lock:
        current = _background.get(key)
        if current is not None:
            current.users += 1
            return
        _background[key] = _Background(key, START_DELAY_S if delay_s is None else delay_s)


def stop_for(holder: StoreHolder) -> None:
    """The close hook: the last user of a store closing stops its background runner (its own holder closes with it)."""
    with _lock:
        if id(holder) in _runner_holders:
            _runner_holders.discard(id(holder))
            return
        key = _key(holder)
        current = _background.get(key)
        if current is None:
            return
        current.users -= 1
        if current.users > 0:
            return
        del _background[key]
    current.stop()


def running(path: Path | str) -> bool:
    """Whether a background runner runs for the store whose ``state.db`` is ``path``."""
    with _lock:
        return Path(path).resolve() in _background


register_open_hook(start_for)
register_close_hook(stop_for)
