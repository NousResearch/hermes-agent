"""Keep opener failures local to the other-stores member, not the migration."""

import sqlite3
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import wraps

from hermes_upgrade.passes.api import Deviation

INTEGRITY = Deviation(
    "Q07",
    "Keep a pre-damaged SQLite member unchanged and continue with siblings",
    "The tagged initializer can write before encountering or without reading the damaged pages",
    "PASSES.md Q07",
)


@dataclass(frozen=True)
class _Refusal:
    reason: str
    # Q07 covers a failed original integrity check and non-database bytes; a
    # failed opener (stored permissions, OS error) is reported by path only.
    damage: str = "other-store-open"


def _check_readable(db):
    db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()


REFUSED = "stored permissions prevent opening for write"


def opener_refused(home, key):
    """Whether stored permissions refuse the target's own opener a write to the existing store at key.

    An existing main file must be writable (an absent one is created in its directory) and its
    nearest existing directory must admit a new entry (the journal, or the store itself). Only the
    engine's platform-neutral opener fact counts (POSIX mode/ownership, Windows read-only attribute
    and ACL); a staged copy or a privilege is never the opener's access.
    """
    if home.opener_writable(key) is False:
        return True
    parent = key.rpartition("/")[0]
    while (writable := home.opener_writable(parent)) is None and parent:
        parent = parent.rpartition("/")[0]
    return writable is not True


def protect(binding, variants):
    @contextmanager
    def open_work(ctx, member, write, machine):
        home, key = member.home, member.key
        refusal = None
        work = None
        with ExitStack() as stack:
            try:
                if home.store_exists(key):
                    reader = home.store_reader(key)
                    _check_readable(reader)
                    # Binding only opens for write after a slot probes pending.
                    if write and reader.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                        refusal = _Refusal("original failed SQLite integrity checking", "Q07")
                if write and refusal is None and opener_refused(home, key):
                    refusal = _Refusal(REFUSED)
                if refusal is None:
                    work = stack.enter_context(binding.open_work(ctx, member, write, machine))
            except sqlite3.DatabaseError as exc:
                code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
                damaged = code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
                refusal = _Refusal("could not open SQLite store", "Q07" if damaged else "other-store-open")
            except (sqlite3.Error, OSError):
                refusal = _Refusal("could not open SQLite store")
            if refusal is not None:
                scratch = stack.enter_context(_scratch())
                yield scratch, refusal
            else:
                assert work is not None
                yield work

    def save(db, state, stopped):
        if binding.save and not isinstance(state.extra, _Refusal):
            binding.save(db, state, stopped)

    return replace(binding, open_work=open_work, save=save), tuple(map(_variant, variants))


@contextmanager
def _scratch():
    db = sqlite3.connect(":memory:")
    try:
        yield db
    finally:
        db.close()


def _wrap(fn, *, probe):
    @wraps(fn)
    def call(db, state):
        if isinstance(state.extra, _Refusal):
            if probe:
                return True
            state.stop(state.extra.damage, f"{state.key}: {state.extra.reason}.")
        return fn(db, state)

    return call


def _variant(variant):
    pending = variant.pending
    pending = (_wrap(pending, probe=True) if callable(pending) else
               {key: _wrap(fn, probe=True) for key, fn in pending.items()})
    return replace(
        variant, pending=pending,
        run=_wrap(variant.run, probe=False) if variant.run else None,
        phases={key: _wrap(fn, probe=False) for key, fn in variant.phases.items()},
        deviations=(*variant.deviations, INTEGRITY),
    )
