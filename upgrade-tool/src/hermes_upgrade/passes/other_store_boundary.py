"""Keep opener failures local to the other-stores member, not the migration.

Only the original input and the tagged opener's stored facts are this member's outcome (PASSES.md
Q07 and "Existing modes and failed openers"). The engine's read/staging machinery (probe copies,
stage allocation, copy and recovery) is not the input: its failures propagate with their cause and
roll the pair back (ROUTINES.md "Continue after damage": never catch arbitrary I/O failures).

Looking at the original (an entry's type and mode, the main file's header) is neither: a look that
fails says nothing about the store. It is never read as "absent" or "rollback mode"; the member is
left untouched and reported once, and the pair goes on.
"""

import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from functools import cache, partial

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import Deviation, Member, Refused
from hermes_upgrade.passes.store_look import UNOBSERVED, StoreUnobserved, unobserved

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
    directory: str | None = None  # the directory that refused, before the store was reached

    def message(self, key):
        if self.directory is not None:
            return f"{self.directory}: {self.reason}; {key} was not opened."
        return f"{key}: {self.reason}."


class _Look:
    """The observing methods of a home view; a failed observation is ``StoreUnobserved``, never an answer.

    Only for calls that look at the original. Writes, readers and stages go to the view itself. Once
    this pair has staged the store, a look can reach the tool's own copy: such a failure keeps its
    type, as does one of a read grant the look started (``store_look.unobserved``).
    """

    __slots__ = ("_home",)

    def __init__(self, home: HomeView) -> None:
        self._home = home

    def __getattr__(self, name):
        if name not in _LOOKS:
            raise AttributeError(name)
        observe = getattr(self._home, name)

        def look(key, *args, **kwargs):
            # The entry asked about: a companion for the questions that name one.
            suffix = {"companion": args[:1], "companion_removable": args[:1],
                      "store_journal_idle": ("-journal",)}.get(name, ())
            return _asked(self._home, key + "".join(suffix), partial(observe, key, *args, **kwargs))

        return look


_LOOKS = frozenset({"info", "companion", "linked_store_fault", "opener_writable", "store_directory",
                    "store_exists", "store_wal_mode", "store_remnants", "store_journal_idle",
                    "companion_removable"})


def _asked(home, key, observe):
    try:
        return observe()
    except (OSError, ValueError) as exc:
        unobserved(home, exc, key)


def _check_readable(db):
    db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()


_DENIED = "stored permissions prevent opening"
REFUSED = "stored permissions prevent opening for write"


def original_refusal(home, key):
    """Why no reader may open the original store at ``key``; ``None`` if one may, or nothing is there.

    For an opener outside ``protect``, asked before anything opens the store: the engine's rule for a
    database with links or several names, then the read half of the one predicate (``_read_refusal``).
    A store this pair has staged was admitted then and is not asked again: what is there now is the
    tool's own copy.
    """
    if home.staged(key):
        return None
    look = _Look(home)
    try:
        return look.linked_store_fault(key) or _read_refusal(_Look(home.before()), key, above=look)
    except StoreUnobserved:
        return UNOBSERVED


def _read_refusal(home, key, *, above=None):
    """The read half of the one predicate: the types and stored modes of the entries SQLite reads.

    A companion it would use that is no regular file fails the opener whatever the reader finds, so it
    is refused here, before the reader copies or opens the family. ``above``: the view that shows the
    directory with a repair an earlier pass staged, where ``home`` shows only the original.
    """
    # Without a reached owned repair, nothing below a parent without stored search access can be
    # looked up: the opener fails as SQLite does.
    if _denied(_parent(above or home, key)[1], _SEARCH):
        return _DENIED
    if (reason := _directory_refusal(home, key, _SEARCH)) is not None:
        return reason
    main = home.info(key)  # is_file() answers "absent" for a main that cannot be looked at
    if main is None or main.kind != "file":
        return None
    if _denied(main, _READ):
        return _DENIED
    # The entry's type first: a link's own mode says nothing.
    if (suffix := _not_file(home, key)) is not None:
        return f"stored {suffix} is not a regular file"
    return _DENIED if _unreadable_companion(home, key) else None


def write_refusal(home, key, *, switch=False):
    """Why the reached opener cannot make its first write to the store at ``key``; ``None`` if it can.

    The write half of the one predicate of every binding, on every platform. It follows what that write
    will do, not the header the store has now: ``switch`` says that the reached opener first switches the
    store to WAL.
    The main must be writable (an absent one is created in its directory), each companion the write
    uses must be a regular file SQLite may read and write, or unlink where it is a remnant (``_need``),
    and the directory must admit a new entry. Only the original's stored permissions count, a tagged
    repair staged before included: POSIX mode and ownership, or the engine's platform-neutral opener
    fact (Windows read-only attribute and ACL). A staged copy or a privilege is never the opener's
    access.
    """
    look = home if isinstance(home, _Look) else _Look(home)
    try:
        return _write_refusal(look, key, switch)
    except StoreUnobserved:
        return UNOBSERVED


def _write_refusal(home, key, switch):
    main = home.info(key)
    if _denied(main, _WRITE) or home.opener_writable(key) is False:
        return REFUSED
    try:
        if (suffix := _not_file(home, key, switch)) is not None:
            return f"stored {suffix} is not a regular file"
        if any(_companion_refused(home, key, suffix, switch) for suffix in _companions(home, key, switch)):
            return REFUSED
    except StoreUnobserved as exc:
        if not (isinstance(exc.__cause__, PermissionError) and _denied(main, _READ)):
            raise
        # An unreadable main is the reader's own failure.
    if _linked(home, key):
        return _directory_refusal(home, key, _WRITE | _SEARCH)  # nothing is created beside the link
    return None if _admits_entries(home, key) else REFUSED


def _admits_entries(home, key):
    """Whether the nearest existing directory above ``key`` takes new entries, as the opener needs."""
    parent, info = _parent(home, key)
    if _denied(info, _WRITE | _SEARCH):
        return False
    while (writable := home.opener_writable(parent)) is None and parent:
        parent = parent.rpartition("/")[0]
    return writable is True


def _companions(home, key, switch=False):
    """The companions the opener meets, whatever they are: ``-journal`` always (every first open looks
    for a hot one), ``-wal``/``-shm`` in WAL mode or once it switches the store to WAL (``switch``),
    and a ``-wal`` it unlinks beside an absent or empty main."""
    wal, unlinked = switch or home.store_wal_mode(key), home.store_remnants(key)
    return tuple(suffix for suffix in ("-journal", "-wal", "-shm")
                 if suffix == "-journal" or wal or suffix in unlinked)


def _need(home, key, suffix, *, writing):
    """The access SQLite needs to an existing regular companion it meets: bits, 0 for none.

    Observed with SQLite 3.55.0 (tests/passes/test_store_refusals.py compares every combination). A
    rollback journal is read when it is not empty, and played back when its first byte is not zero;
    a write outside WAL mode, also the one that switches to WAL, goes through an existing journal,
    empty or not. A WAL-mode store ignores an empty or finished one.
    """
    if suffix == "-journal" and (not writing or home.store_wal_mode(key)) and home.store_journal_idle(key):
        return 0
    return _READ | _WRITE if writing else _READ


def _companion_refused(home, key, suffix, switch):
    info = home.companion(key, suffix)
    if info is None:
        return False
    if suffix in home.store_remnants(key):
        return not home.companion_removable(key, suffix)
    need = _need(home, key, suffix, writing=True)
    # The entries beside a linked main are not the database's; without POSIX modes such a store is
    # admitted only when it has no companion at all (engine.home.linked_fault).
    return _denied(info, need) or bool(
        need & _WRITE and not _linked(home, key) and home.opener_writable(key + suffix) is False)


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


def repairable(home, path, mode):
    """Whether a tagged best-effort chmod of an existing entry changes something and can be made.

    One the tool cannot make either (another owner, a read-only filesystem, an entry that cannot be
    looked up) is left out of the plan, as the release ignores its failure; the stored mode decides.
    """
    try:
        info = home.info(path)
    except (OSError, ValueError) as exc:
        if home.own_failure(exc, path):
            raise
        return False
    return (info is not None and info.mode is not None and info.mode != mode
            and info.owned_by_effective_user is not False and home.may_chmod(path))


def repair(home, path, mode):
    if repairable(home, path, mode):
        home.chmod(path, mode)


def _prepare(home, directories, repairs):
    """The tagged constructor's directory steps, in its order, before it touches or opens the store.

    For each of ``directories``: ``mkdir(exist_ok=True)``, which is required, then a best-effort chmod.
    The first mkdir that fails ends the constructor: the steps before it stay, the store is not
    reached, and the directory is what the one report names. A reached constructor (``repairs``)
    creates a missing directory here, so that it stays when the store refuses the open after it. A
    chmod that grants owner search is applied to the live directory under a journaled, recoverable
    grant (Overlay.grant_search), so that the entries below can be looked up. Only a proved right to
    create a directory lets the constructor go on: a refused or an unknown one ends it there.
    """
    for path in directories:
        may: bool | None = True
        try:
            info = home.info(path)
            # mkdir does not follow a link that leads nowhere: the name exists.
            broken = (info.kind != "dir" if info is not None else
                      home.info(path, follow_symlinks=False) is not None)
            # Known before anything is staged: a refused mkdir must not surface at the commit.
            if info is None and not broken and path in repairs:
                may = _may_mkdir(home, path)
        except (OSError, ValueError) as exc:
            if home.own_failure(exc, path):
                raise  # a directory this pair created
            if isinstance(exc, ValueError):
                broken = True  # a loop
            elif not isinstance(exc, PermissionError):
                return _Refusal("cannot be examined", directory=path)
            elif path not in repairs and _denied(_parent(home, path)[1], _SEARCH):
                return None  # no start is reached: the store below that directory is the one report (_judge)
            else:
                broken, may = False, False
        if broken:
            return _Refusal("not a directory", directory=path)
        if may is False:
            return _Refusal("stored permissions prevent using this directory", directory=path)
        if may is not True:
            return _Refusal("could not determine whether this directory can be created", directory=path)
        if path in repairs:
            if info is None:
                home.mkdir(path, mode=repairs[path])
            repair(home, path, repairs[path])
    return None


def _may_mkdir(home, path) -> bool | None:
    """Whether the constructor may create ``path``, a mode repair of its parent staged before included.

    ``None``: not established. Only ``True`` authorizes the mkdir and the steps after it.
    """
    if not _admits_entries(home, path):
        return False
    info = _parent(home, path)[1]
    if info is not None and info.mode is not None and info.owned_by_effective_user is True:
        return True  # the owner's stored bits, which _admits_entries has checked
    # Another owner's mode does not say which class applies here. Without POSIX modes no repair is
    # staged, and adding a directory is a right of its own.
    return home.permits("create", path)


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


def _directory_refusal(home, key, required):
    """Why SQLite cannot use the directory of the file a linked main names, or ``None``.

    That directory, not the link's own (``_parent``), is where it opens the main and creates the
    companions. No opener creates it: a tagged mkdir makes the parent of the configured path.
    """
    if not _linked(home, key):
        return None
    writing = bool(required & _WRITE)
    try:
        info = home.store_directory(key)
    except StoreUnobserved as exc:
        if isinstance(exc.__cause__, PermissionError):
            return "stored permissions prevent opening"  # below a directory without search access
        if isinstance(exc.__cause__, ValueError):
            return "stored link does not lead to a file"  # a loop
        raise
    if info is None or info.kind != "dir":
        # Nothing is there to read; only an opener that would create the store fails.
        return "stored link names a file in a missing directory" if writing else None
    if _denied(info, required):
        return "stored permissions prevent opening" + (" for write" if writing else "")
    return None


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
    unlinked = home.store_remnants(key)
    return any(info is not None and suffix not in unlinked
               and _denied(info, _need(home, key, suffix, writing=False))
               for suffix in _companions(home, key) for info in (home.companion(key, suffix),))


def _probe(home, key, write, repairs, directories, switch=None):
    """Decide this member from its original input and stored modes, before the binding stages.

    On the write path a reached tagged constructor's repairs come first (``repairs``), then the
    original is judged as it finds it. A read-only view repairs nothing. A store the tool leaves for
    its damage (Q07), or because a fact about it could not be observed, keeps its modes too; one whose
    opener fails keeps the repair, as in the release.
    """
    look, undo = _Look(home), None
    try:
        if write and (refused := _prepare(home, directories, repairs)) is not None:
            return refused
        # A database with a link or several names: the engine decides before anything is opened.
        if (reason := look.linked_store_fault(key)) is not None:
            return _Refusal(reason)
        if write and key in repairs and repairable(home, key, repairs[key]):
            undo = home.savepoint(key)
            home.chmod(key, repairs[key])
        refusal = _judge(home, look, key, write, switch)
    except StoreUnobserved:
        refusal = _Refusal(UNOBSERVED)
    if undo is not None and refusal is not None and (refusal.damage == "Q07" or refusal.reason == UNOBSERVED):
        undo()
    return refusal


def _judge(home, look, key, write, switch):
    """``switch()``: the reached opener switches the store to WAL before its first write. SQLite then
    uses -wal/-shm, so a denied one fails that write ("unable to open database file") and a
    non-file one fails the opener too: the member is refused before staging, never published
    from a private stage that had no companion. It reads the main file's header, so it is asked
    only after the member-local refusals of an unreadable main or companion (GWB-02-ORDER): the
    transition is never inspected on a main the opener itself cannot open.
    """
    if (reason := _read_refusal(look, key)) is not None:
        return _Refusal(reason)
    if home.store_exists(key):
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
    if (main := look.info(key)) is not None and main.kind != "file":
        return _Refusal("stored main is not a regular file")
    if (reason := _directory_refusal(look, key, _WRITE | _SEARCH)) is not None:
        return _Refusal(reason)
    reason = write_refusal(look, key, switch=switch is not None and _asked(home, key, switch))
    return None if reason is None else _Refusal(reason)


def _family(member: Member, *, all_suffixes: bool) -> Iterator[Member]:
    """The existing companions a write to this member can change.

    A declaration only: one that cannot be observed is left out, and a member whose write depends
    on it is refused by ``_probe`` before anything is staged.
    """
    look = _Look(member.home)
    try:
        # Nothing below a parent without stored search access can be looked up yet; open_work
        # repairs it first (a reached owned repair) or refuses the member.
        if _denied(_parent(look, member.key)[1], _SEARCH):
            return
        suffixes = ("-journal", "-wal", "-shm") if all_suffixes else _companions(look, member.key)
    except StoreUnobserved:
        return
    for suffix in suffixes:
        with suppress(StoreUnobserved):
            key = member.key + suffix
            info = look.info(key, follow_symlinks=False)
            # A link is never SQLite's companion (_not_file); a mode repair alone goes through it.
            if info is not None and (info.kind == "file" or (all_suffixes and look.info(key) is not None)):
                yield Member(member.home, key)


def _observe_switched(home, key):
    """Refuse a switch to WAL beside a companion the stage could not look at (Overlay.unobserved).

    ``_probe`` looked at both before anything was staged, so such a stage is this open's own and holds
    no work yet; a later open in the pair is refused by ``_probe``.
    """
    look = _Look(home)
    try:
        for suffix in ("-wal", "-shm"):
            look.companion(key, suffix)
    except StoreUnobserved:
        home.discard(key)
        raise


type Admitted = Callable[..., bool]
type Repairs = Callable[..., Mapping[str, int]]
type Switches = Callable[..., bool]


def protect(binding, variants, *, admitted: Admitted | None = None, repairs: Repairs | None = None,
            switches: Switches | None = None, directories: tuple[str, ...] = (),
            chmods_companions: bool = False):
    """Wrap a binding with the store boundary.

    ``admitted(ctx, member, machine)`` is the pass's no-open policy (for example a known
    unsupported provider): when it is false the binding decides alone and this boundary never
    reads the family or reports it. ``repairs(ctx, member, machine)`` maps home-relative paths to
    the modes a reached tagged opener sets before it opens SQLite: they are staged before the store
    is judged, each only where the tool can make it (``repairable``). Stage writability never counts
    as a grant. ``directories`` are the directories every tagged opener creates (``mkdir``) first; one
    the tool creates is a reached opener's, and ``binding.writes`` must declare it (``_prepare``).
    ``switches(ctx, member, machine)`` is true when the reached opener switches a store that is
    not in WAL mode to WAL before its first write: its -wal/-shm then take part like those of a
    WAL-mode store (the engine removes the companions the stage's switch used, as SQLite's last
    close does). Without it the initial journal mode decides alone.
    ``chmods_companions``: the tagged opener repairs the modes of -wal/-shm whatever the journal
    mode. The boundary declares the store family; ``binding.writes`` only names what else the
    binding writes (a parent directory it repairs).
    """

    @contextmanager
    def open_work(ctx, member, write, machine):
        if admitted is not None and not admitted(ctx, member, machine):
            with binding.open_work(ctx, member, write, machine) as work:
                yield work
            return
        reached = repairs(ctx, member, machine) if repairs is not None else {}
        granted = reached if write else {}
        # Asked by _probe only after the member-local read refusals (GWB-02-ORDER).
        switch = cache(partial(switches, ctx, member, machine)) if write and switches is not None else None
        refusal = _probe(member.home, member.key, write, granted, directories, switch)
        with ExitStack() as stack:
            if refusal is None:
                try:
                    work = stack.enter_context(binding.open_work(ctx, member, write, machine))
                    if switch is not None and switch():
                        _observe_switched(member.home, member.key)
                except StoreUnobserved:
                    refusal = _Refusal(UNOBSERVED)
            if refusal is not None:
                # A read-only look does not take the reached opener's own steps (its mkdirs and chmods):
                # they precede the failure and stay, so the write open takes them and decides.
                work = None, Refused(refusal.damage, refusal.message(member.key),
                                     final=write or refusal.reason == UNOBSERVED
                                     or not (reached or refusal.reason == _DENIED))
            yield work

    def writes(ctx, member):
        yield from _family(member, all_suffixes=chmods_companions)
        if binding.writes is not None:
            yield from binding.writes(ctx, member)

    return (replace(binding, open_work=open_work, writes=writes),
            tuple(replace(v, deviations=(*v.deviations, INTEGRITY)) for v in variants))
