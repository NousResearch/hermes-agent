"""Keep opener failures local to the other-stores member, not the migration.

Only the original input and the tagged opener's stored facts are this member's outcome (PASSES.md
Q07 and "Existing modes and failed openers"). The engine's read/staging machinery (probe copies,
stage allocation, copy and recovery) is not the input: its failures propagate with their cause and
roll the pair back (ROUTINES.md "Continue after damage": never catch arbitrary I/O failures).
"""

import sqlite3
from collections.abc import Callable, Mapping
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
# SQLite checks a present rollback journal on every first open; it uses -wal/-shm only in WAL
# mode. Which entries those are, and whether the store is in WAL mode, the engine answers for
# this boundary and for its own stage alike (engine.home.companion, family_wal_mode). A
# connection must read (a writer also write) each companion it uses.
_READ, _WRITE, _SEARCH = 4, 2, 1


@dataclass(frozen=True)
class _Refusal:
    reason: str
    # Q07 covers a failed original integrity check and non-database bytes; a
    # failed opener (stored permissions) is reported by path only.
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
    if home.opener_writable(key) is False or _companion_refused(home, key):
        return True
    parent = key.rpartition("/")[0]
    while (writable := home.opener_writable(parent)) is None and parent:
        parent = parent.rpartition("/")[0]
    return writable is not True


def _companion_refused(home, key):
    """Whether SQLite would use an existing companion that stored permissions keep it from writing.

    ``-wal``/``-shm`` count in WAL mode, a rollback journal only when it is not empty. The engine
    refuses such a store before staging (StoreMemberReadOnlyError), which must stay member-local.
    """
    try:
        wal = home.store_wal_mode(key)
    except PermissionError:
        return False  # an unreadable main is the reader's own failure
    for suffix in ("-wal", "-shm") if wal else ("-journal",):
        info = home.companion(key, suffix)
        if info is None or info.kind != "file" or (suffix == "-journal" and not info.size):
            continue
        if _denied(info, _WRITE) or (not _linked(home, key) and home.opener_writable(key + suffix) is False):
            return True
    return False


def _denied(info, required):
    if info is None or info.mode is None:
        return False
    if info.owned_by_effective_user is True:
        return info.mode & (required << 6) != required << 6
    return all(info.mode & (required << bits) != required << bits for bits in (0, 3, 6))


def _parent(home, key):
    parent = key.rpartition("/")[0]
    while (info := home.info(parent)) is None and parent:
        parent = parent.rpartition("/")[0]
    return parent, info


def _repaired(info, mode):
    # A tagged best-effort chmod succeeds only for the owner; otherwise the stored mode stays.
    if info is None or mode is None or info.mode is None or info.owned_by_effective_user is not True:
        return info
    return replace(info, mode=mode)


def followed(home, key):
    """The entry a path leads to, as ``Path.exists`` and SQLite's unixAccess see it.

    ``None`` when a link there leads nowhere: a missing file, a loop, an unsearchable directory.
    """
    try:
        return home.info(key)
    except (OSError, ValueError):
        leaf = home.info(key, follow_symlinks=False)
        if leaf is not None and leaf.kind == "symlink":
            return None
        raise


def _linked(home, key):
    main = home.info(key, follow_symlinks=False)
    return main is not None and main.kind == "symlink"


def _directory_refusal(home, key, required, repairs):
    """Why SQLite cannot use the directory of the file a linked main names, or ``None``.

    That directory, not the link's own (``_parent``), is where it opens the main and creates the
    companions. No opener creates it: a tagged mkdir makes the parent of the configured path.
    """
    if not _linked(home, key):
        return None
    writing = bool(required & _WRITE)
    try:
        info = home.store_directory(key)
    except PermissionError:
        return "stored permissions prevent opening"  # below a directory without search access
    except ValueError:
        return "stored link does not lead to a file"  # a loop
    if info is None or info.kind != "dir":
        # Nothing is there to read; only an opener that would create the store fails.
        return "stored link names a file in a missing directory" if writing else None
    for path, mode in repairs.items():
        repaired = home.info(path)
        if repaired is not None and (repaired.dev, repaired.ino) == (info.dev, info.ino):
            info = _repaired(info, mode)
    if _denied(info, required):
        return "stored permissions prevent opening" + (" for write" if writing else "")
    return None


def _companions(home, key, switch=False):
    # Every first open checks a present rollback journal (hot-journal test), also in WAL mode.
    # An opener that switches the store to WAL before its first write (``switch``) opens -wal and
    # maps -shm from that point, whatever the initial journal mode was.
    return ("-journal", "-wal", "-shm") if switch or home.store_wal_mode(key) else ("-journal",)


def _not_file(home, key, switch=False):
    """The first companion the opener uses that is not a regular file (a link, a directory).

    SQLite opens a used companion as a file and does not follow a link there, whatever it names:
    the journal, the WAL or its shared-memory index cannot be opened, so the opener fails. One it
    does not use (-wal/-shm beside a store that stays in rollback mode) is never opened and decides
    nothing. Two refusals are the tool's own rule, not an SQLite failure: it reports a user's entry
    rather than remove it or work around it. Beside an empty or absent main, SQLite would unlink a
    nonempty -wal/-journal as a deleted store's remnant; beside a WAL-mode main, it would ignore a
    -journal link to an empty or missing file.
    """
    for suffix in _companions(home, key, switch):
        info = home.companion(key, suffix)
        if info is not None and info.kind != "file":
            return suffix
    return None


def _unreadable_companion(home, key):
    return any(_denied(home.companion(key, suffix), _READ) for suffix in _companions(home, key))


def _unwritable(home, key, repairs, switch=False):
    main = home.info(key)
    if main is not None and main.mode is None:
        return opener_refused(home, key)  # no POSIX modes (Windows): the OS's own access decision
    if _denied(_repaired(main, repairs.get(key)), _WRITE):
        return True
    # No tagged opener repairs a companion before opening: their stored modes decide.
    if any(_denied(home.companion(key, suffix), _READ | _WRITE)
           for suffix in _companions(home, key, switch)):
        return True
    if _linked(home, key):
        return False  # nothing is created beside the link; _directory_refusal checked the real one
    parent, info = _parent(home, key)
    if info is not None and info.mode is None:
        return opener_refused(home, key)
    return _denied(_repaired(info, repairs.get(parent)), _WRITE | _SEARCH)


def _grant_parent(home, key, repairs):
    """Run a reached tagged parent repair before looking at any child, as the opener does.

    v1.0.2:hermes_cli/observability/shared_metrics.py:195-218 chmods the parent directory before
    it touches the outbox or the store. Nothing below an owned parent without owner search can be
    looked up, so its repair is requested first; the engine applies a chmod that grants owner
    search to the live directory under a journaled, recoverable grant (Overlay.grant_search).
    The binding's own repair later requests the same mode again.
    """
    parent, info = _parent(home, key)
    mode = repairs.get(parent)
    if mode is not None and _denied(info, _SEARCH) and _repaired(info, mode) is not info:
        home.chmod(parent, mode)


def _probe(home, key, write, repairs, switch=None):
    """Decide this member from its original input and stored modes, before the binding stages.

    ``switch()``: the reached opener switches the store to WAL before its first write. SQLite then
    uses -wal/-shm, so a denied one fails that write ("unable to open database file") and a
    non-file one fails the opener too: the member is refused before staging, never published
    from a private stage that had no companion. It reads the main file's header, so it is asked
    only after the member-local refusals of an unreadable main or companion (GWB-02-ORDER): the
    transition is never inspected on a main the opener itself cannot open.
    """
    if write:
        _grant_parent(home, key, repairs)
    # A database with a link or several names: the engine decides before anything is opened.
    if (reason := home.linked_store_fault(key)) is not None:
        return _Refusal(reason)
    # Without a reached owned repair, nothing below a parent without stored search access can be
    # looked up: the opener fails as SQLite does.
    if _denied(_parent(home, key)[1], _SEARCH):
        return _Refusal("stored permissions prevent opening")
    if (reason := _directory_refusal(home, key, _SEARCH, repairs)) is not None:
        return _Refusal(reason)
    if home.store_exists(key):
        if _denied(home.info(key), _READ):
            return _Refusal("stored permissions prevent opening")
        # The entry's type first: a link's own mode says nothing.
        if (suffix := _not_file(home, key)) is not None:
            return _Refusal(f"stored {suffix} is not a regular file")
        if _unreadable_companion(home, key):
            return _Refusal("stored permissions prevent opening")
        try:
            reader = home.store_reader(key)
            _check_readable(reader)
            # Binding only opens for write after a slot probes pending.
            if write and reader.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                return _Refusal("original failed SQLite integrity checking", "Q07")
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            if code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            return _Refusal("could not open SQLite store", "Q07")
    if not write:
        return None
    if (main := home.info(key)) is not None and main.kind != "file":
        return _Refusal("stored main is not a regular file")
    if (reason := _directory_refusal(home, key, _WRITE | _SEARCH, repairs)) is not None:
        return _Refusal(reason)
    switching = switch is not None and switch()
    if (suffix := _not_file(home, key, switching)) is not None:
        return _Refusal(f"stored {suffix} is not a regular file")
    if _unwritable(home, key, repairs, switching):
        return _Refusal(REFUSED)
    return None


type Admitted = Callable[..., bool]
type Repairs = Callable[..., Mapping[str, int]]
type Switches = Callable[..., bool]


def protect(binding, variants, *, admitted: Admitted | None = None, repairs: Repairs | None = None,
            switches: Switches | None = None):
    """Wrap a binding with the store boundary.

    ``admitted(ctx, member, machine)`` is the pass's no-open policy (for example a known
    unsupported provider): when it is false the binding decides alone and this boundary never
    reads the family or reports it. ``repairs(ctx, member, machine)`` maps home-relative paths to
    the modes a reached tagged opener sets before it opens SQLite; only those, and only on entries
    owned by the effective user, count as a grant. Stage writability never does.
    ``switches(ctx, member, machine)`` is true when the reached opener switches a store that is
    not in WAL mode to WAL before its first write: its -wal/-shm then take part like those of a
    WAL-mode store (the engine removes the companions the stage's switch used, as SQLite's last
    close does). Without it the initial journal mode decides alone.
    """

    @contextmanager
    def open_work(ctx, member, write, machine):
        if admitted is not None and not admitted(ctx, member, machine):
            with binding.open_work(ctx, member, write, machine) as work:
                yield work
            return
        granted = repairs(ctx, member, machine) if write and repairs is not None else {}
        # Asked by _probe only after the member-local read refusals (GWB-02-ORDER).
        switch = (lambda: switches(ctx, member, machine)) if write and switches is not None else None
        refusal = _probe(member.home, member.key, write, granted, switch)
        with ExitStack() as stack:
            if refusal is not None:
                yield stack.enter_context(_scratch()), refusal
            else:
                yield stack.enter_context(binding.open_work(ctx, member, write, machine))

    def save(db, state, stopped):
        if binding.save and not isinstance(state.extra, _Refusal):
            binding.save(db, state, stopped)

    def writes(ctx, member):
        # Nothing below a parent without stored search access can be looked up yet; open_work
        # repairs it first (a reached owned repair) or refuses the member.
        if _denied(_parent(member.home, member.key)[1], _SEARCH):
            return iter(())
        return binding.writes(ctx, member)

    return (replace(binding, open_work=open_work, save=save, writes=binding.writes and writes),
            tuple(map(_variant, variants)))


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
