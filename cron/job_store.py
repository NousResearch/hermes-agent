"""Read and reconcile cron job definitions with profile-local runtime rows.

The jobs module owns the active profile, lock and atomic writes. Access them only at
call time so a nested repair observes the same profile and lock as its caller.
"""

import copy
import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Optional

from cron import jobs as owner, store_health
from cron.constants import DECLARATIVE_JOB_EXTRAS, JOB_DEFINITION_FIELDS

logger = logging.getLogger("cron.jobs")


# --- Definition / runtime split (#75607) ---
#
# jobs.json holds what the operator declared; <cron dir>/runtime.db (cron/runtime_state.py) holds what
# the scheduler observed. Callers still see ONE merged dict per job: load_jobs() merges, owner.save_jobs()
# splits, so a fire that only advances bookkeeping never rewrites jobs.json.

# Scheduler-owned fields are the COMPLEMENT of the authored schema (cron/constants.py): every key
# that is neither a JOB_DEFINITION_FIELDS entry nor a DECLARATIVE_JOB_EXTRAS entry is runtime, so a
# scheduler field added later (quota_hold_until, ...) cannot silently bring back per-fire jobs.json
# rewrites. The cost runs the other way and is benign: an authored field not yet listed there (or a
# hand-added key) lives in runtime.db — still stored and merged back, never lost. ``_``-prefixed
# keys are runtime; ``repeat.completed`` is split out of the declarative ``repeat`` as
# ``repeat_completed``.
_RUNTIME_REPEAT_COMPLETED = "repeat_completed"
_RUNTIME_SCHEDULE_DIGEST = "_definition_schedule_digest"
# Bookkeeping keys of the runtime row itself, never copied onto the job. The last three were written
# by an earlier revision of this store and are read so an existing runtime.db upgrades in place.
_RUNTIME_ROW_KEYS = frozenset({
    _RUNTIME_REPEAT_COMPLETED, _RUNTIME_SCHEDULE_DIGEST,
    "_definition_digest", "_schedule_digest", "runtime_tombstone",
})
# Derived from the schedule; dropped when the declared schedule changed behind the scheduler's back
# (hand edit, restored jobs.json) so the due scan recomputes them (_recover_missing_next_run).
_SCHEDULE_DERIVED_FIELDS = ("next_run_at", "pending_slot")


def _is_runtime_field(key: str) -> bool:
    if key == "repeat":
        return False  # declarative ``times``; _split_job moves only its ``completed`` counter
    return key.startswith("_") or (
        key not in JOB_DEFINITION_FIELDS and key not in DECLARATIVE_JOB_EXTRAS)


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _schedule_digest(definition: dict[str, Any]) -> str:
    """Digest of what the derived instants were computed from: the schedule, and the job's own
    timezone when it pins one (its wall clock)."""
    schedule, timezone = definition.get("schedule"), definition.get("timezone")
    return _canonical_digest([schedule, timezone] if timezone else schedule)


def _has_legacy_runtime(record: dict[str, Any]) -> bool:
    """True for a jobs.json record still carrying scheduler state (pre-split store, or written by an
    older Hermes after a downgrade)."""
    repeat = record.get("repeat")
    return any(_is_runtime_field(k) for k in record) or (
        isinstance(repeat, dict) and "completed" in repeat)


def _split_job(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """One merged job -> ``(definition for jobs.json, runtime row)``."""
    definition: dict[str, Any] = {}
    runtime: dict[str, Any] = {}
    for key, value in job.items():
        (runtime if _is_runtime_field(key) else definition)[key] = copy.deepcopy(value)
    repeat = definition.get("repeat")
    if isinstance(repeat, dict) and "completed" in repeat:
        repeat = dict(repeat)
        runtime[_RUNTIME_REPEAT_COMPLETED] = repeat.pop("completed")
        definition["repeat"] = repeat
    runtime[_RUNTIME_SCHEDULE_DIGEST] = _schedule_digest(definition)
    return definition, runtime


def _merge_job(definition: dict[str, Any], runtime: Optional[dict[str, Any]]) -> dict[str, Any]:
    """jobs.json record + its runtime row -> the merged dict every caller works with, built IN PLACE
    on ``definition`` (both inputs are freshly parsed and private to this load). Per field: a
    scheduler field the jobs.json record itself carries wins (a pre-split store, an older Hermes
    after a downgrade, or a hand edit wrote it, so it is the newest word on THAT field); the runtime
    row supplies every field the record does not carry. Never whole-record: one stray key must not
    discard the rest of the row (``repeat.completed`` gone = a capped job firing past its limit)."""
    job = definition
    if not runtime:
        return job
    carried = set(definition)
    for key, value in runtime.items():
        if key not in _RUNTIME_ROW_KEYS and key not in carried:
            job[key] = value
    repeat = job.get("repeat")
    if (_RUNTIME_REPEAT_COMPLETED in runtime and isinstance(repeat, dict)
            and "completed" not in repeat):
        job["repeat"] = {**repeat, "completed": runtime[_RUNTIME_REPEAT_COMPLETED]}
    if runtime.get("runtime_tombstone") and "state" not in carried:
        _complete_job_record(job)
    stored_digest = runtime.get(_RUNTIME_SCHEDULE_DIGEST)
    if stored_digest and stored_digest != _schedule_digest(definition):
        logger.info(
            "Cron job %r: schedule changed outside the scheduler; recomputing its next run",
            definition.get("id"))
        for key in _SCHEDULE_DERIVED_FIELDS:
            if key not in carried:
                job.pop(key, None)
    return job


def _recover_pending_definitions() -> None:
    """Finish a save interrupted between committing runtime.db and replacing jobs.json. The journal
    is applied only when jobs.json is still the file that save started from (or is unreadable); if
    jobs.json moved on since, that newer file wins and the journal is dropped."""
    from cron.runtime_state import acknowledge_pending_definitions, load_pending_definitions

    store = owner._current_cron_store()
    with owner._jobs_lock():
        pending, generation_id, base_digest = load_pending_definitions(store.cron_dir)
        if pending is None:
            return
        current = owner._peek_jobs_unlocked()
        current_digest = None if current is None else _canonical_digest(current)
        applied = True
        if current_digest != _canonical_digest(pending):
            if current is None or current_digest == base_digest:
                logger.warning(
                    "Completing an interrupted cron save: writing %d job definition(s) to %s",
                    len(pending), store.jobs_file)
                owner._write_definitions_file(store.jobs_file, pending)
            else:
                applied = False
                logger.warning(
                    "Discarding an interrupted cron save's pending definitions: %s was changed "
                    "after that save started, so the newer file is kept", store.jobs_file)
        try:
            acknowledge_pending_definitions(store.cron_dir, generation_id or "", applied=applied)
        except OSError as exc:
            # Only cleanup may be deferred. A failed definition rewrite above must still
            # stop the load rather than expose an old schedule with new run state.
            if exc.errno not in store_health.UNWRITABLE_ERRNOS:
                raise
            store_health.note_unwritable(exc, "cron journal cleanup deferred", "load", cron_dir=store.cron_dir)


def _normalize_repeat_completed(jobs: list[dict[str, Any]]) -> bool:
    """Coerce every ``repeat.completed`` to a non-negative int in place; True if any changed.

    A hand-edited "completed" that is not a non-negative int (null, "2", 1.0, -5, Infinity)
    would crash every counter reader (None += 1, "2" + 1), render as "None/3" / "2.0/3", or
    grant extra runs; normalize it once here so readers can trust a non-negative int.
    OverflowError: json.loads turns Infinity / 1e999 into float inf, and int(inf) raises.
    Runs on the MERGED view: repeat.completed normally lives in runtime.db, not jobs.json."""
    changed = False
    for job in jobs:
        rep = job.get("repeat")
        if isinstance(rep, dict) and "completed" in rep and (
                type(rep["completed"]) is not int or rep["completed"] < 0):
            try:
                rep["completed"] = max(int(rep["completed"]), 0)
            except (TypeError, ValueError, OverflowError):
                rep["completed"] = 0
            changed = True
    return changed


def _load_jobs(*, recover: bool) -> list[dict[str, Any]]:
    store = owner._current_cron_store()
    jobs_file = store.jobs_file
    owner.ensure_dirs()
    # Stamp BEFORE reading (fail-safe, see _record_load_stamp): a racing write then forces the
    # merge.
    pre_read_stamp = _jobs_file_stamp(jobs_file)
    if not jobs_file.exists():
        if recover and _journal_pending(store.cron_dir):
            return _reload_locked(recover)
        _record_load_stamp(None)
        _record_loaded_runtime(None)
        return []

    try:
        data, _strict_retry = owner._parse_jobs_file(jobs_file)
    except OSError as e:
        logger.error("IOError reading jobs.json: %s", e)
        raise RuntimeError(f"Failed to read cron database: {e}") from e
    except Exception as e:
        logger.error("Failed to auto-repair jobs.json: %s", e)
        raise RuntimeError(f"Cron database corrupted and unrepairable: {e}") from e

    # Accept the canonical dict, or a bare list (auto-repair); any other top-level shape is
    # corruption. Repair details are logged only by the locked pass (an unlocked pass re-runs
    # under the lock below), so each warning is emitted once per repair.
    repair = "had invalid control characters" if _strict_retry else None
    notes: list[str] = []
    unmergeable = False  # disk shape owner._peek_jobs_unlocked cannot read: only a replace save fixes it
    if isinstance(data, dict):
        jobs = data.get("jobs", [])
        if isinstance(jobs, dict):
            # ID-keyed map from external tools: flatten (inline "id" wins, else the key), skip junk.
            # owner._peek_jobs_unlocked deliberately does NOT flatten, so a merging save refuses this
            # shape; the repair below rewrites it with replace=True.
            skipped = [k for k, v in jobs.items() if not isinstance(v, dict)]
            if skipped:
                notes.append(f"Skipping {len(skipped):d} non-dict entr{('y' if len(skipped) == 1 else 'ies')} in id-keyed jobs map: {', '.join(map(repr, skipped))}")
            jobs = [{**v, "id": v.get("id") or k} for k, v in jobs.items() if isinstance(v, dict)]
            repair = "id-keyed jobs map flattened to list"
            unmergeable = True
        elif not isinstance(jobs, list):
            notes.append(f"Replacing invalid jobs.json 'jobs' field ({type(jobs).__name__}) with an empty list")
            jobs = []
            repair = "invalid jobs field replaced with list"
            unmergeable = True
    elif isinstance(data, list):
        jobs = data
        repair = "bare list wrapped as dict"
    else:
        raise RuntimeError(
            f"Cron database corrupted: expected {{'jobs': [...]}}, got {type(data).__name__}")
    junk = [j for j in jobs if not isinstance(j, dict)]
    if junk:
        # Every reader and the due scan index records as dicts: one junk entry would crash the
        # whole tick and freeze every healthy sibling job, so skip it like the id-keyed map does.
        # Types only: the raw values are arbitrary file content and must not reach the logs.
        notes.append(f"Skipping {len(junk)} non-object entr{'y' if len(junk) == 1 else 'ies'} in jobs.json (types: {', '.join(sorted({type(j).__name__ for j in junk}))})")
        jobs = [j for j in jobs if isinstance(j, dict)]
        repair = repair or "non-object entries dropped"
    for record in jobs:
        # Identity BEFORE the merge and split: runtime rows are keyed by id, so a record still
        # carrying an older writer's ``job_id`` (or no id) would lose its scheduler state on the
        # migration save. Same rule as the due scan's _normalize_due_scan_records.
        if not record.get("id"):
            record["id"] = record.pop("job_id", None) or uuid.uuid4().hex[:12]
            repair = repair or "missing job id restored"
    from cron.runtime_state import read_store

    runtime_rows, stored_rows, journal_pending = read_store(store.cron_dir)
    if _must_reload_locked(jobs_file, pre_read_stamp, interrupted=journal_pending and recover):
        return _reload_locked(recover)
    records = list(jobs)  # every entry is a dict now (junk dropped above)
    legacy = sum(1 for j in records if _has_legacy_runtime(j))
    # Digest the records as parsed, BEFORE the in-place merge below adds runtime fields to them.
    definitions_digest = _canonical_digest(jobs)
    jobs = [_merge_job(j, runtime_rows.get(str(j.get("id")))) for j in jobs]
    if _normalize_repeat_completed(jobs):
        repair = repair or "invalid repeat.completed normalized"
    if legacy and not repair:
        # Lossless: the merged view already holds every value; the save moves scheduler state
        # into runtime.db and strips it from jobs.json, atomically via the pending journal.
        repair = f"moved scheduler state of {legacy} job(s) into {store.cron_dir / 'runtime.db'}"
    # Persist even an empty result, or an all-junk store repeats the repair on every tick.
    if repair:
        if not getattr(owner._jobs_lock_state, "depth", 0):
            # An unlocked snapshot may predate a locked writer's update to a job it already holds
            # (the shrink-merge only restores missing ids), so re-read and repair under the lock.
            with owner._jobs_lock():
                return _load_jobs(recover=recover)
        for note in notes:
            logger.warning("%s", note)
        _record_loaded_runtime(None)  # the repair save must write every row it migrates
        # Keep the shrink-merge (a degraded-lock sibling's create may have landed since the read)
        # unless disk is STILL a shape the merge would refuse: a sibling may have rewritten it.
        try:
            owner.save_jobs(jobs, replace=unmergeable and owner._peek_jobs_unlocked() is None)
            logger.warning("Auto-repaired jobs.json (%s)", repair)
        except OSError as exc:  # repaired in memory; the next load retries the persist
            store_health.note_unwritable(exc, f"jobs.json repair ({repair}) not persisted", "load")
        # The save cleared the stamp and the runtime snapshot either way, so the next save in this
        # section takes the full merge and rewrites every row.
        return jobs
    _record_load_stamp(pre_read_stamp)
    _record_loaded_runtime(
        {str(j["id"]): stored_rows.get(str(j["id"])) for j in records if j.get("id")},
        definitions_digest)
    return jobs


def _journal_pending(cron_dir: Path) -> bool:
    from cron.runtime_state import read_store
    return read_store(cron_dir)[2]


def _jobs_file_stamp(jobs_file: Path) -> Optional[tuple[int, int, int]]:
    """Shrink-merge fast-path stamp ``(mtime_ns, size, ino)``; ``None`` if unstatable. ``st_ino`` is
    included because every writer uses mkstemp+rename, so a same-size write in one mtime quantum
    can't false-match."""
    try:
        st = jobs_file.stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def _must_reload_locked(
    jobs_file: Path, pre_read_stamp: Optional[tuple[int, int, int]], *, interrupted: bool,
) -> bool:
    """Whether this load cannot use what it read: an ``interrupted`` save must be finished first, or a
    writer replaced jobs.json during an unlocked load. The definitions and runtime rows just read may
    then be a pair that never existed (a removed job without its row)."""
    return interrupted or (
        not getattr(owner._jobs_lock_state, "depth", 0) and _jobs_file_stamp(jobs_file) != pre_read_stamp)


def _reload_locked(recover: bool) -> list[dict[str, Any]]:
    """Finish an interrupted save, then read both files under ONE lock section: released in between,
    the next writer's half-done save would be read as a pair."""
    with owner._jobs_lock():
        if recover:
            _recover_pending_definitions()
        return _load_jobs(recover=False)


def _recovered_rows(cron_dir: Path, recovered: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Runtime rows for disk-only records a shrink-merge keeps that still carry scheduler state. Each
    carried field is the newest word on THAT field only, so it is laid over the stored row: one
    hand-added key must not erase the job's repeat progress or claims."""
    from cron.runtime_state import load_runtime_states

    carrying = [j for j in recovered if j.get("id") and _has_legacy_runtime(j)]
    stored = load_runtime_states(cron_dir) if carrying else {}
    return {str(j["id"]): _split_job(_merge_job(copy.deepcopy(j), stored.get(str(j["id"]))))[1]
            for j in carrying}


def _record_load_stamp(stamp: Optional[tuple[int, int, int]]) -> None:
    """Remember jobs.json's stamp for the enclosing owner._jobs_lock() section (no-op outside one) so the
    save path can skip the shrink-merge when disk provably hasn't changed. Capture it BEFORE
    reading: a mid-read sibling then mismatches (fail-safe); stamping after would certify an
    unseen write.

    Stamping after the read would let that sibling's write be certified as "seen" without being in the
    loaded payload, wrongly suppressing the recovery. See #80703.
    """
    if getattr(owner._jobs_lock_state, "depth", 0):
        owner._jobs_lock_state.load_stamp = stamp


def _record_loaded_runtime(
    rows: Optional[dict[str, Optional[str]]], definitions_digest: Optional[str] = None,
) -> None:
    """Remember what this owner._jobs_lock() section loaded — each runtime row's stored text (so its save
    rewrites only rows it changed; text, because callers mutate the merged dicts in place) and the digest of jobs.json's records (so an unchanged-definition save need not
    re-parse the file while the load stamp still matches, #80703). Same lifecycle as the stamp: set by
    load_jobs() inside a section, cleared on section entry/exit and after every save (a stale
    snapshot must never suppress a write)."""
    if getattr(owner._jobs_lock_state, "depth", 0):
        owner._jobs_lock_state.loaded_runtime = rows
        owner._jobs_lock_state.loaded_definitions_digest = definitions_digest if rows is not None else None


def _disk_definitions_digest(jobs_file: Path) -> tuple[bool, Optional[str]]:
    """``(known, digest)`` of jobs.json's records: from the load snapshot when the stamp proves the
    file unchanged since, else by re-reading it. ``digest`` is None for a pre-split (legacy),
    non-canonical (bare list, or parsed only with ``strict=False``) or unreadable file — all force
    the full save path, or a structural repair would be skipped and re-reported on every load."""
    stamp = getattr(owner._jobs_lock_state, "load_stamp", None)
    loaded = getattr(owner._jobs_lock_state, "loaded_definitions_digest", None)
    if stamp is not None and loaded is not None and _jobs_file_stamp(jobs_file) == stamp:
        return True, loaded
    if not jobs_file.exists():
        return False, None
    try:
        data, lenient = owner._parse_jobs_file(jobs_file)
    except (OSError, ValueError):  # unreadable, undecodable or not JSON at all
        return True, None
    on_disk = data.get("jobs", []) if isinstance(data, dict) else None
    if lenient or not isinstance(on_disk, list) or any(
            isinstance(j, dict) and _has_legacy_runtime(j) for j in on_disk):
        return True, None
    return True, _canonical_digest(on_disk)


def _raw_disk_digest(jobs_file: Path) -> Optional[str]:
    """Digest of jobs.json's records exactly as on disk (what _recover_pending_definitions compares
    against); None when unreadable."""
    stamp = getattr(owner._jobs_lock_state, "load_stamp", None)
    loaded = getattr(owner._jobs_lock_state, "loaded_definitions_digest", None)
    if stamp is not None and loaded is not None and _jobs_file_stamp(jobs_file) == stamp:
        return loaded
    on_disk = owner._peek_jobs_unlocked()
    return None if on_disk is None else _canonical_digest(on_disk)


def _definitions_changed(jobs_file: Path, definitions: list[Any]) -> bool:
    """Whether jobs.json must be rewritten: missing, unreadable, still carrying pre-split scheduler
    state, or its records differ from ``definitions``."""
    exists, digest = _disk_definitions_digest(jobs_file)
    return not exists or digest is None or digest != _canonical_digest(definitions)


def _complete_job_record(job: dict[str, Any]) -> None:
    """Retire *job* in place as a terminal completion (record kept for `cronjob list`)."""
    job.update(enabled=False, state="completed", next_run_at=None)
