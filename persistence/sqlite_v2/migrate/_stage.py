"""Phases P2 to P4 of the migration: create the staged sqlite-v2 files, run the legacy-to-sqlite-v2 steps, build
the projections.

P2 gives each of ``staged/payloads.db``, ``staged/projections.db`` and ``staged/state.db`` the provider's schema with
``_ddl.initialize`` (one transaction per file, stamp last) under the legacy store's identity (``store_instance_id``,
``store_created_at_utc``, ``db_file_generation``, else values derived from the run clock), then opens one writable
holder on them so the provider's open hooks create what they own (the hosted-room tables), then records
``steps('init')`` in ``work.db``. A P2 that did not record its step is redone from blank files. Every holder the
migration opens starts no background job runner (:func:`_holder`): the staged files change only by the phase writing
them.

P3 runs ``_forward.STEPS`` on one attached connection (``_runner``). P4 switches each file to WAL and builds the
projections through the provider's own jobs on a holder over ``staged/state.db``: the rollup fold (``fold_now``) and
the search feed to the head (``feed_now``); the fold's wall-clock stamp (``rollup_state.folded_at``) is then set to the
run clock, an earlier watermark the next fold only rescans from, so a rerun writes the same bytes.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .. import _ddl
from ._layout import V2_FILES, Layout
from ._runner import Ctx, open_attached, open_work, run
from ._switch import open_writer

__all__ = ["INIT_STEP", "create_files", "migrate", "project", "step_names", "store_identity", "unsupported"]

INIT_STEP = "init"


def step_names() -> list[str]:
    """Every P3 step in run order (the kill matrix enumerates them)."""
    from ._forward import STEPS

    return [step.name for step in STEPS]


def _init_done(layout: Layout) -> bool:
    if not layout.work_db.exists():
        return False
    with closing(open_work(layout.work_db)) as conn:
        return conn.execute("SELECT 1 FROM steps WHERE name = ? AND status = 'done'", (INIT_STEP,)).fetchone() is not None


def _iso(value: Optional[str]) -> Optional[float]:
    try:
        return datetime.fromisoformat(value).timestamp() if value else None
    except ValueError:
        return None


def store_identity(source: Path, now: float) -> tuple[str, float, str]:
    """``(store_id, created_at, file_generation)`` the staged files take: the legacy store's own, else derived from
    the run clock (so a rerun derives the same)."""
    from ._preflight import connect_ro

    with closing(connect_ro(source, immutable=True)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM state_meta WHERE key IN"
                                 " ('store_instance_id', 'store_created_at_utc', 'db_file_generation')").fetchall())

    def derived(name: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hermes:migrate-store:{now!r}:{name}"))

    return (meta.get("store_instance_id") or derived("store_id"), _iso(meta.get("store_created_at_utc")) or now,
            meta.get("db_file_generation") or derived("file_generation"))


@contextmanager
def _holder(state_db: Path) -> Iterator[Any]:
    """A writable holder on the staged store whose open starts no background job runner (the runner's documented
    switch, set while the holder opens): the projections are built by P4 alone, so nothing races its cursor and the
    files change only by the phase writing them."""
    from .._holder import StoreHolder
    from ..projections.runner import ENV_SWITCH

    previous = os.environ.get(ENV_SWITCH)
    os.environ[ENV_SWITCH] = "0"
    try:
        holder = StoreHolder(state_db)
    finally:
        if previous is None:
            os.environ.pop(ENV_SWITCH, None)
        else:
            os.environ[ENV_SWITCH] = previous
    try:
        yield holder
    finally:
        holder.close()


def _open_hooks(state_db: Path) -> None:
    """One writable open and close of the staged store: the provider's open hooks create the tables they own."""
    from ..gateway import _hosted_schema

    with _holder(state_db) as holder:
        _hosted_schema.ensure_profile(holder)


def _begin(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE")


def create_files(layout: Layout, source: Path, *, now: float) -> bool:
    """P2. Whether the files were created now (False when ``steps('init')`` was already done)."""
    if _init_done(layout):
        return False
    layout.staged_dir.mkdir(parents=True, exist_ok=True)
    for name in V2_FILES:
        for suffix in ("", "-journal", "-wal", "-shm"):
            Path(f"{layout.staged(name)}{suffix}").unlink(missing_ok=True)
    store_id, created_at, generation = store_identity(source, now)
    for name in V2_FILES:
        os.close(os.open(layout.staged(name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))  # as the legacy store
        with closing(sqlite3.connect(str(layout.staged(name)), isolation_level=None)) as conn:
            _ddl.initialize(conn, name, store_id=store_id, now=created_at, file_generation=generation,
                            begin=lambda conn=conn: _begin(conn))
    _open_hooks(layout.staged("state.db"))
    with closing(open_work(layout.work_db)) as conn:
        conn.execute("INSERT INTO steps(name, status, finished) VALUES (?, 'done', 0)"
                     " ON CONFLICT(name) DO UPDATE SET status = 'done'", (INIT_STEP,))
    return True


def _connect(layout: Layout, source: Path) -> sqlite3.Connection:
    return open_attached(layout.staged("state.db"), layout.staged("projections.db"), layout.staged("payloads.db"),
                         layout.work_db, source)


def migrate(layout: Layout, source: Path, *, now: float, chunk: int = 20_000,
            progress: Callable[[dict[str, Any]], None] = lambda _r: None) -> list[dict[str, Any]]:
    """P3: every forward step not yet done, resumable after a kill."""
    from ._forward import STEPS

    with closing(_connect(layout, source)) as conn:
        return run(Ctx(conn, now, chunk), list(STEPS), progress)


def project(layout: Layout, *, now: float) -> int:
    """P4: switch the staged files to WAL, fold the rollup and feed the search index to the head; returns the
    search cursor (``search_state.indexed_through_msg``)."""
    from ..projections import rollup, search_feeder

    for name in V2_FILES:
        with closing(open_writer(layout.staged(name))) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
    with _holder(layout.staged("state.db")) as holder:
        rollup.fold_now(holder)
        search_feeder.feed_now(holder)
        with holder.read() as conn:
            top, cursor = conn.execute("SELECT (SELECT COALESCE(MAX(id), 0) FROM messages),"
                                       " (SELECT indexed_through_msg FROM pj.search_state WHERE singleton = 1)"
                                       ).fetchone()
        if int(cursor or 0) < int(top):
            raise RuntimeError(f"the search feed stopped at {cursor}, short of the head {top}")
    with closing(open_writer(layout.staged("projections.db"))) as conn:
        conn.execute("UPDATE rollup_state SET folded_at = ? WHERE singleton = 1", (now,))
    return int(cursor or 0)


def unsupported(source: Path) -> list[str]:
    """The source's non-empty families this migrator does not carry: a store holding any is refused."""
    from ._forward import unsupported_families
    from ._preflight import connect_ro

    with closing(connect_ro(source)) as conn:
        return unsupported_families(conn)


def refuse_invalid_payloads(source: Path) -> None:
    """Refuse, before any write, a source whose carried admission payload is not valid JSON
    (``_fwd_ledgers.refuse_invalid_payloads``)."""
    from ._fwd_ledgers import refuse_invalid_payloads as refuse
    from ._preflight import connect_ro

    with closing(connect_ro(source)) as conn:
        refuse(conn, source)
