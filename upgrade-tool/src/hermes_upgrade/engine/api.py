"""The public engine surface: the only engine module a migration imports.

Contract and rationale: ``upgrade-tool/docs/DESIGN.md`` sections 4 to 6 and 8. This module defines
shapes only; the engine implements the protocols.
"""

import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

type Scope = Literal["root", "each-home"]


class UpgradeError(Exception):
    """Base class for every error the tool raises on purpose."""


class VerificationError(UpgradeError):
    """A staged result is not what the target release would have produced.

    Foreign-key reasons: ``invalid-foreign-key-schema`` for a schema, lineage,
    or unresolved-finding problem; ``new-foreign-key-violation`` for a new or
    increased orphan key; ``absent-referenced-table`` for such a violation
    whose final parent is absent; ``unprojectable-foreign-key`` when a final
    orphan's projected parent columns were not a legal referenced key before.
    If a release ever needs the last case, it would require a logical comparison
    against the before data without requiring uniqueness. Other failures use ``None``.
    ``store`` is the store label; ``table`` and ``constraint`` are the literal
    table name and SQLite's foreign-key ordinal, when known.
    """

    def __init__(self, *args: object, reason: Literal[
        'invalid-foreign-key-schema', 'new-foreign-key-violation', 'absent-referenced-table',
        'unprojectable-foreign-key',
    ] | None = None, store: str | None = None, table: str | None = None,
                 constraint: int | None = None) -> None:
        super().__init__(*args)
        self.reason = reason
        self.store = store
        self.table = table
        self.constraint = constraint


class ReadOnlyViewError(UpgradeError):
    """A write was attempted through a read-only view (inside ``needed`` or a marker)."""


class CommitAccessError(UpgradeError):
    """A directory needed for publication cannot be used with the planned permissions."""


class DiscardError(UpgradeError):
    """A staged edit cannot be discarded independently; the release pair must fail."""

    def __init__(self, path: str, reason: Literal['dependent-operation', 'family-member']) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f'cannot discard {path}: {reason}')


class StoreFamilyError(UpgradeError):
    """A SQLite family cannot be used safely; ``path`` is home-relative.

    Reasons: ``out-of-scope`` for a nonregular or unaddressable member; ``member-changed`` for an
    independent recovery-data edit or an operation that would split a family; ``member-readonly`` when SQLite
    needs write access to the named recovery member; ``writer-open`` when a raw family
    operation would consume an open writer's family; ``checkpoint-failed`` when a staged
    writer has an open transaction or its private WAL cannot be checkpointed.
    """

    def __init__(self, path: str, reason: Literal[
        'out-of-scope', 'member-changed', 'member-readonly', 'writer-open',
        'checkpoint-failed',
    ], *, detail: str | None = None) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f'{detail or f"SQLite family {reason}"}: {path}')


class StoreCompanionError(StoreFamilyError, VerificationError, sqlite3.OperationalError):
    """A main or recovery member is a link or another non-file, which SQLite's opener refuses
    (reason ``out-of-scope``)."""

    def __init__(self, path: str) -> None:
        what = 'companion' if path.endswith(('-wal', '-shm', '-journal')) else 'main'
        super().__init__(path, 'out-of-scope', detail=f'store {what} is not a regular file')
        self.reason = 'out-of-scope'


class StoreMemberReadOnlyError(StoreFamilyError, sqlite3.OperationalError):
    """SQLite would need write access to this recovery member (reason ``member-readonly``)."""

    def __init__(self, path: str) -> None:
        super().__init__(path, 'member-readonly',
                         detail='unable to open database file: read-only SQLite member')


@dataclass(frozen=True, slots=True)
class StoreLineage:
    """One before-to-final SQLite table mapping; ``columns`` are (before, final) pairs.

    Use literal schema identifiers, not SQL. Unlisted names map to themselves.
    Maps are one-to-one and scoped to one store and migration, not chained across
    intermediate names. They establish identity for FK verification, not row fidelity.
    """

    before: str
    after: str
    columns: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class EntryInfo:
    """Metadata of one entry as the overlay shows it. A field the platform cannot supply is ``None``.

    ``dev`` and ``ino`` identify an untouched or moved original; a staged replacement has a different
    identity, never a predicted final one.
    """

    kind: Literal["file", "dir", "symlink", "other"]
    mode: int | None
    uid: int | None
    gid: int | None
    dev: int | None
    ino: int | None
    nlink: int | None
    size: int | None
    mtime_ns: int | None
    ctime_ns: int | None
    link_target: str | None
    owned_by_effective_user: bool | None


class HomeView(Protocol):
    """One Hermes home seen through the transaction overlay.

    Relative paths are POSIX strings relative to the home. Reads return the staged version of a
    path when one exists, else the original. Inside ``Step.needed`` and ``Marker.present`` the view
    is read-only: every method in the write group raises ``ReadOnlyViewError``.
    """

    @property
    def id(self) -> str:
        """``"root"`` or ``"profile:<name>"``."""
        ...

    @property
    def is_root(self) -> bool: ...

    @property
    def profile(self) -> str | None:
        """The profile name, ``None`` for the root home."""
        ...

    # Reads.
    def before(self) -> HomeView:
        """Return the read-only view of this home at the start of the release pair.

        No staged content, entry, mode or link changes from any step are visible.
        Store readers see the original SQLite family, never the staged family.
        All write methods raise ``ReadOnlyViewError``. Calling ``before()`` on
        this view is equivalent; the view is valid for the step that obtains it.
        """
        ...

    def exists(self, rel: str) -> bool: ...
    def is_file(self, rel: str) -> bool: ...
    def is_dir(self, rel: str) -> bool: ...
    def read_bytes(self, rel: str) -> bytes: ...
    def read_prefix(self, rel: str, size: int) -> bytes:
        """At most the first ``size`` bytes of a file or of a store's main file, reflecting the overlay.

        Costs ``size``, not the file: use it for headers (a store's journal-mode bytes, a magic
        number). Never stages the file.
        """
        ...

    def read_text(self, rel: str) -> str:
        """UTF-8 text; a leading BOM is dropped (the engine re-adds it on ``write_text``)."""
        ...

    def iterdir(self, rel: str = "") -> Iterator[str]:
        """Relative paths of the direct children of a directory, sorted."""
        ...

    def glob(self, pattern: str) -> Iterator[str]:
        """Relative paths matching a ``pathlib`` glob pattern, sorted."""
        ...

    def fingerprint(self, rel: str) -> tuple[int, str] | None:
        """Stream the visible regular file and return (size, lowercase SHA-256).

        Follow links as read_bytes does. Return None for absent or non-file entries;
        propagate read errors. Read-only and available in predicates.
        """
        ...

    def store_exists(self, rel: str) -> bool:
        """Whether a SQLite store's main file exists. Never stages it."""
        ...

    def store_digest(self, rel: str) -> str:
        """SHA-256 (hex) of the main file ``store(rel)`` would expose right after staging.

        Read-only: sidecars are recovered on a private copy by the same statements staging runs,
        and nothing is staged. Lets a pass name, before it may write, a file derived from that image.
        """
        ...

    def store_reader(self, rel: str, *, private: bool = False) -> sqlite3.Connection:
        """A read-only snapshot of the logical family at open. Later writes do not change it.

        The engine never opens an original with a connection that can write to it or to its
        sidecars; it owns closing the connection. ``private``: SQLite reads a complete private copy
        even of a clean original, so an SQLite error never means that the original cannot be read;
        that is ``engine.home.StoreUnreadableError``.
        """
        ...

    # Writes (transaction only).
    def writable(self, rel: str) -> Path:
        """The staged copy of an existing file, copied on first call, for in-place edits."""
        ...

    def create(self, rel: str, *, follow_symlinks: bool = True) -> Path:
        """A staged path for a file that does not exist yet; parents are created.

        With ``follow_symlinks=False``, address the leaf entry itself. After
        ``remove(rel)``, this creates a regular file at the removed link's name
        without touching its target; both edits commit or roll back together.
        """
        ...

    def write_bytes(self, rel: str, data: bytes) -> None: ...
    def write_in_place(self, rel: str, data: bytes) -> None:
        """Rewrite the existing regular file ``rel`` (a leaf link followed) in place at commit: the
        same inode, so no directory write access is needed and hard links share the new bytes; the
        original bytes and mode are saved first and written back into the same inode on rollback and
        recovery. Only where the release writes in place; ``write_bytes`` replaces."""
        ...

    def write_text(self, rel: str, text: str) -> None:
        """Replace or create a UTF-8 text file, keeping an existing file's BOM and newline style."""
        ...

    def verify_published(self, rel: str) -> None:
        """Verify the file staged at ``rel`` once more after it is published.

        The commit trusts a verified stage and its atomic rename; for a file flagged here it also
        hashes the published file and compares it with the staged fingerprint before the operation
        is acknowledged, and a mismatch fails the commit (recovery then completes or rolls back).
        For a result whose release rereads the committed file, such as an identity. The file must
        be staged in this transaction; ``discard`` drops the flag with the stage.
        """
        ...

    def remove(self, rel: str) -> None:
        """Delete a file or a directory tree at commit; a missing path is an error."""
        ...

    def move(self, src: str, dst: str) -> None:
        """Rename within this home at commit; ``dst`` must not exist."""
        ...

    def move_store_raw(self, src: str, dst: str, *, companions: Mapping[str, str | None]) -> None:
        """Move a main and named companions without opening or validating database bytes.

        Map every present suffix (-wal, -shm, -journal) to a home-relative destination
        or None to leave it in place. Absent named companions are ignored. A missing
        disposition, open writer or unsafe member is refused before any move is staged.
        """
        ...

    def copy(self, src: str, dst: str, *, preserve_metadata: bool = False,
             source_home: HomeView | None = None) -> None:
        """Create ``dst`` as a byte-for-byte copy of the file ``src``; ``dst`` must not exist.

        A verbatim copy is exempt from the engine's parse check: it is as well-formed as its source.
        With ``preserve_metadata``, copy stat metadata like ``shutil.copy2``, with the engine's
        private staging and destination ownership rules. ``source_home`` selects another view
        of the same transaction, otherwise read from this home. The source is not edited.
        """
        ...

    def copy_text(
        self, src: str, dst: str, *, encoding: Literal["utf-8", "utf-8-sig"], newline: Literal["\n", "\r\n"]
    ) -> None:
        """Create ``dst`` from the text of ``src``: decoded strictly with ``encoding``, written as UTF-8
        without a byte-order mark and with ``newline`` line ends, keeping whether the last line is ended.

        For releases that copy a file as text. Like ``copy`` it is exempt from the parse check; the
        engine verifies instead that the staged bytes are exactly this transformation of the source.
        """
        ...

    def rmdir(self, rel: str) -> None:
        """Delete an EMPTY real directory at commit, as ``os.rmdir`` does: a link, a file or a
        directory with any known child (also one ``iterdir`` hides) raises ``OSError``. Publication
        is ``os.rmdir`` itself: a directory that is not empty then stays exactly as it is."""
        ...

    def permits(self, action: str, rel: str, dst: str | None = None) -> bool | None:
        """Whether the release's own operation on the ORIGINAL entries would be allowed to this
        process: ``write`` (the existing file in place), ``create`` (missing parents included),
        ``remove``, ``replace`` (the engine's rename over a rewritten file), ``move`` (to ``dst``)
        or ``rmdir`` (an empty real directory). Read-only; ACLs, the read-only attribute and the
        sticky bit decide as for the release. ``None`` when not established."""
        ...

    def mkdir(self, rel: str, *, mode: int = 0o700, exist_ok: bool = False) -> None:
        """Create an empty directory at commit (missing parents included); never changes an existing one."""
        ...

    def chmod(self, rel: str, mode: int) -> None:
        """Set the permission bits of an existing file or directory at commit.

        The original keeps its mode until commit; rollback restores it. Exception: when this
        chmod gives owner read to an owned regular original that lacks it, the first read of
        that original in the transaction journals a ``READ_GRANT`` and adds the owner read/write
        bits of this chmod to the live file (the release repairs before it reads); a transaction
        that does not commit and every undo restore the original mode. On a file that the
        transaction also rewrites, the staged copy gets the mode. A symlink is followed. On
        Windows the call is accepted and changes nothing.

        One exception, the release's repair before it opens a store: when the original is an
        owned regular file without owner read and this chmod grants owner read, the first read
        of it in the transaction journals a ``READ_GRANT`` and then adds the owner read/write
        bits of this chmod to the live original, so the step reads the repaired original. A
        transaction that does not commit restores the original mode, and so does rollback.
        """
        ...

    def info(self, rel: str = "", *, follow_symlinks: bool = True) -> EntryInfo | None:
        """Metadata of an entry as the overlay shows it, ``None`` when it does not exist. Read-only."""
        ...

    def opener_writable(self, rel: str = "") -> bool | None:
        """Whether the stored permissions let this account's own opener write the entry; read-only.

        A file: open it for write; a directory: create entries in it. ``None`` when the entry has no
        original (absent, or only created or removed in this transaction). Platform-neutral: POSIX
        applies the mode/ownership rule (privileges such as root's do not count); Windows evaluates
        the read-only attribute and the access the process token is granted by the entry's security
        descriptor. The original is judged, never a staged
        copy, and the answer never depends on ``EntryInfo.mode`` (``None`` on Windows).
        """
        ...

    def unlinkable(self, rel: str) -> bool | None:
        """Whether this account is proved able to unlink the entry itself (a link, not its target); read-only.

        ``True`` only for a regular file or a symbolic link; ``False`` also when the proof is
        missing (a directory or Windows junction, another kind, an unreadable fact). ``None`` when
        the entry has no original (absent, or only created or removed in this transaction). It is a
        question about deletion, not about writing (``opener_writable``): Windows needs no read-only
        attribute and DELETE on the entry or FILE_DELETE_CHILD on its directory (or an enabled
        restore privilege); POSIX needs write and search on the directory for the effective user, in
        a sticky directory ownership of the entry or the directory by that user (never a capability
        or euid 0 alone, nor an unmapped or overflow owner ID), and an entry whose name is no mount
        point in the mount table.
        The original is judged, never a staged copy.
        """
        ...

    def staged(self, rel: str) -> bool:
        """Whether what is at ``rel`` is the transaction's own (staged or created), not an original."""
        ...

    def own_failure(self, exc: Exception, rel: str) -> bool:
        """Whether a question about ``rel`` failed with ``exc`` on the tool's side: at an entry that is
        ``staged``, or in a read grant the question started. A pass that turns a failed look at an
        original into its member's report lets such an error through, and the pair rolls back."""
        ...

    def store_remnants(self, rel: str) -> tuple[str, ...]:
        """The companion suffixes (``-journal``, ``-wal``) SQLite unlinks without reading them when it
        opens this store, because its main is absent or empty. Read-only."""
        ...

    def store_journal_idle(self, rel: str) -> bool:
        """Whether SQLite, on opening this store, leaves its regular ``-journal`` alone: it is empty or
        finished. A WAL-mode store then never uses it. Read-only."""
        ...

    def companion_removable(self, rel: str, suffix: str) -> bool:
        """Whether this account is proved able to unlink that companion of the store: a regular file
        in a directory that allows it, a repair of the directory staged earlier included. Read-only."""
        ...

    def may_chmod(self, rel: str) -> bool:
        """Whether the commit could change this entry's mode (its owner or root, a writable
        filesystem). For a release's best-effort chmod: ask first and leave a refused one out, because
        a staged mode change that cannot be made refuses the release pair. Read-only."""
        ...

    def user_access(self, rel: str, sid: str) -> bool | None:
        """Windows: whether the entry's DACL holds one ACCESS_ALLOWED ACE for ``sid`` covering
        FILE_ALL_ACCESS, inheritable to files and subdirectories on a directory (OI|CI), and not
        INHERIT_ONLY; inherited ACEs count. ``None`` when not established (any other platform, an
        unreadable descriptor, an entry the overlay creates or replaces). Read-only. (Owner ruling
        D4, 2026-12-16.)"""
        ...

    def grant_user_access(self, rel: str, sid: str, *, subtree: bool = False) -> None:
        """Windows: at commit, append that ACE to the entry's DACL (a NULL DACL becomes one with only
        it); with ``subtree``, also to every entry below that lacks it (files without inheritance
        flags), never through a reparse point and never on a file with more than one name. Applied
        after every other operation of the commit; rollback restores each prior DACL. Outside
        Windows the commit fails with ``OSError``. (Owner ruling D4, 2026-12-16.)"""
        ...

    def location(self, rel: str = "") -> str:
        """The real absolute path this entry has (or would have) in the installation, symlinks resolved.

        Never a staging path. For comparing with absolute paths recorded in the data; never for I/O.
        """
        ...

    def savepoint(self, rel: str) -> Callable[[], None]:
        """Remember the edit staged for the file ``rel`` (none, a CREATE, a REPLACE, a removal, a
        pending mode; bytes and mode of its stage). The returned call puts exactly that back.

        For a best-effort write that failed: ``discard`` would also drop what an earlier pass
        staged. Between the two only ``rel`` may be edited. A state that cannot be put back raises
        ``UpgradeError``, which refuses the release pair. Not for a store that is open for writing.
        """
        ...

    def discard(self, rel: str) -> None:
        """Cancel staged edits at or below rel, including SQLite recovery members.

        Cancel entry edits (including both ends of a move), writes through a
        current leaf link, and pending metadata. Close discarded store writers.
        Unrelated work remains. If the edit cannot be separated from retained
        work, raise ``DiscardError`` and fail the release pair even if caught.
        """
        ...

    def copy_store(self, src: str, dst: str) -> None:
        """Copy the visible main file and present recovery sidecars without opening SQLite.

        The destination family must be absent. A source with a writable staged connection
        is refused: capturing its recovery members without checkpointing is not supported.
        A copy left unopened is a verbatim forensic artifact; one opened for writing is
        subject to store verification. While a copied family has recovery members, a
        main-only move or removal is refused; discard the whole staged family instead.
        """
        ...

    def promote_store(self, src: str, dst: str) -> None:
        """Consume a new staged store candidate and install its image at dst in the overlay.

        Checkpoint and close the candidate, close dst's staged handles, and replace
        dst's staged content without disturbing its original pre-image. Open dst again
        with store(); the engine verifies the final destination before publishing it.
        """
        ...

    def store(self, rel: str, *, raw: bool = False,
              lineage: tuple[StoreLineage, ...] = ()) -> sqlite3.Connection:
        """A read-write connection to the staged copy of a store (created when missing).

        The connection is in autocommit mode with ``foreign_keys`` off; the step manages its own
        transactions. The engine checkpoints and closes it before verification. With ``raw=True``,
        skip the engine's first-open schema read and recovery checkpoint; SQLite errors from the
        step's statements are not translated. Final verification is unchanged. Before staging,
        refuse with ``sqlite3.OperationalError`` if the original family or its directory does
        not permit the effective user to write in place. Only recovery sidecars needed
        by SQLite participate: main-header bytes 0-15 identify SQLite, and bytes 18-19
        must both be 2 for the WAL (even when empty) and its SHM to participate. A rollback journal
        over 512 bytes participates if its first eight bytes contain SQLite's journal magic.
        An unreadable header or a truncated SQLite signature/header is refused; empty or
        unrecognized main files are left to SQLite so raw repair remains possible.
        A new store checks the directory only. When SQLite can write using existing WAL
        and SHM entries, the engine checks directory access for rename publication separately.
        An earlier staged sidecar with identical
        bytes is accepted, including metadata edits; its staged mode is retained if the
        original sidecar is kept. Refuse an independently staged sidecar with changed
        bytes (including a new sidecar) or removal of a participating recovery sidecar.
        ``lineage`` declares renamed tables or columns for the final foreign-key check.
        Nonempty declarations on repeated opens must agree; omitted declarations retain
        an earlier declaration. Names unchanged at the end of a rebuild need no mapping.
        """
        ...


class Evidence(Protocol):
    """What detection established about the installation before the run (DESIGN.md section 6)."""

    @property
    def floor(self) -> str | None:
        """The highest release proven by a marker, ``None`` when no marker is present."""
        ...

    def has(self, marker_id: str) -> bool:
        """Whether the marker with this id (``"<target>:<id>"``) is present in any home."""
        ...

    def at_least(self, release: str) -> bool:
        """Whether the data is proven to be written by ``release`` or a later one."""
        ...

    def level(self, home: str, datum: str) -> str | None:
        """The highest release proven by a marker for one datum of one home, else ``None``."""
        ...

    def path_admissible(self, home: str, path: str) -> bool:
        """Whether a physical path has not been proven outside the supported release range.

        Independent of the selected target and of evidence levels for components of the file.
        Unknown or absent files are not refused by this check alone.
        """
        ...

    def later_than(self, home: str, datum: str, target: str) -> bool:
        """Whether a marker proves this datum is at a release later in the chain than ``target``."""
        ...


class StepContext(Protocol):
    """What a step unit receives. ``home`` is the root home for ``scope="root"`` steps."""

    @property
    def home(self) -> HomeView: ...

    @property
    def root(self) -> HomeView: ...

    @property
    def homes(self) -> Sequence[HomeView]:
        """Every home, root first, then profiles sorted by name."""
        ...

    @property
    def source(self) -> str: ...

    @property
    def target(self) -> str: ...

    @property
    def evidence(self) -> Evidence: ...

    @property
    def held(self) -> frozenset[str]:
        """Ids of the homes withheld from this migration (see ``Hold``). A step that works across
        homes leaves a held home's data alone."""
        ...

    def progress(self, done: int, total: int) -> None:
        """Report progress inside a long step. Cheap; call it as often as convenient."""
        ...

    def external(self, external_id: str) -> ExternalView:
        """The view of an ``External`` declared by the running migration. KeyError otherwise."""
        ...

    def fail_pair(self, cause: BaseException | str) -> None:
        """Latch a pre-intent failure shared by every context of the running pair.

        The first cause wins and later causes become notes. A latched failure
        aborts after the current step or before commit intent. Raises
        ``UpgradeError`` outside a running, pre-intent pair.
        """
        ...

    def owe(self, kind: str, message: str, *, id: str | None = None) -> None:
        """Record something the run leaves behind, reported at its end: work only Hermes itself can
        do (it needs release files or the network), or damaged input the step left as it was
        (kind ``"damaged"``; DESIGN.md section 5 rule 7). No secrets or data bytes in the message."""
        ...


@dataclass(frozen=True, slots=True)
class Marker:
    """Evidence that data was written by a migration's target release or a later one."""

    id: str
    description: str
    scope: Scope
    present: Callable[[HomeView], bool] | None = None
    datum: str | None = None  # home-relative path the marker speaks about; None = the whole home
    # For a family whose members are found at run time (board stores, rooms inside a store): the
    # data this marker proves, as home-relative paths or "<path>#<member key>". Exactly one of
    # ``present`` and ``members`` is set; with ``members``, ``datum`` stays None.
    members: Callable[[HomeView], Iterable[str]] | None = None


@dataclass(frozen=True, slots=True)
class Step:
    """One migration unit. See DESIGN.md section 5 for the rules a step obeys.

    ``datum`` is the evidence key used for level-based skipping, not necessarily a
    physical path (it can identify one component of a store).
    """

    id: str
    title: str
    scope: Scope
    needed: Callable[[StepContext], bool]
    apply: Callable[[StepContext], None]
    verify: Callable[[StepContext], None] | None = None
    # Evidence key for skipping a datum already later than the migration target (DESIGN.md rule 6).
    datum: str | None = None


@dataclass(frozen=True, slots=True)
class Notice:
    """Work of the target release that only Hermes itself can do, reported even when no step runs.

    ``applies`` is read-only and sees the home as the migration's steps left it. A notice is not
    work for the tool: it never makes a migration needed and is not counted as a step.
    ``entries`` may yield ``(kind, message, member_key)`` to distinguish equal messages for
    distinct members; a legacy ``(kind, message)`` pair retains message-based deduplication.
    """

    id: str
    scope: Scope
    kind: str = ""
    message: str = ""
    applies: Callable[[HomeView], bool] | None = None
    # Read-only; messages and keys must not contain secrets or data bytes.
    entries: Callable[[StepContext], Iterable[tuple[str, str] | tuple[str, str, str]]] | None = None


@dataclass(frozen=True, slots=True)
class Hold:
    """Damage that withholds a whole home from a migration (DESIGN.md section 5 rule 7).

    ``applies`` is read-only and sees the home before any step of the migration ran. It returns the
    message to report (no secrets or data bytes) when the target release could not convert this
    home and cannot repair it itself, else None. A held home is left byte-identical: the engine
    runs no step for it in this migration or in any later migration of the same run, lists it in
    ``StepContext.held`` and reports an ``Owed`` of kind ``"held"``. The other homes proceed.

    ``repairs`` (optional, read-only) names the permission repairs the target release itself makes
    before it opens what ``applies`` inspects: home-relative path -> mode (for example owner read
    on its own store). In a transaction the engine stages them as ``chmod`` of the home before
    ``applies`` runs, and the first read of such an original journals a ``READ_GRANT`` and adds
    the owner read/write bits to the live file, so ``applies`` judges the repaired original. A
    held home's repairs are undone; otherwise they commit with the migration, and rollback
    restores the modes. Outside a transaction (``plan``) nothing is repaired.

    ``datum`` (optional) is the evidence key the repairs belong to. Its target is the only one
    that admits them: where the evidence shows that datum newer than the migration's target (the
    owning step is skipped for level) the engine stages no repair and grants no read, so the
    original keeps its mode and bytes.
    """

    id: str
    applies: Callable[[HomeView], str | None]
    repairs: Callable[[HomeView], dict[str, int]] | None = None
    datum: str | None = None


@dataclass(frozen=True, slots=True)
class External:
    """A Hermes file OUTSIDE the installation that the target release writes when it converts
    (DESIGN.md section 4.7). The only way a migration may touch a path outside the overlay.

    ``locations`` is called lazily and performs no I/O: it returns absolute paths, the first being
    the one the release writes, the others ones it also reads. A migration declares every external
    it may write, so ``plan`` names the paths before anything runs and preflight can refuse.
    """

    id: str
    description: str
    locations: Callable[[], tuple[Path, ...]]


class ExternalView(Protocol):
    """One declared external file as a step sees it. Whole small files only; never a directory."""

    @property
    def id(self) -> str: ...

    @property
    def locations(self) -> tuple[str, ...]:
        """Display paths, in declaration order."""
        ...

    def read_bytes(self, index: int = 0) -> bytes | None:
        """Content of location ``index``; ``None`` when it is absent, not a regular file or
        unreadable. Location 0 shows what an earlier step of this transaction wrote."""
        ...

    def write_bytes(self, data: bytes) -> None:
        """Replace location 0 at commit, creating its parent directories as the release does.
        Staged inside the working directory until then; rollback restores what was there."""
        ...


@dataclass(frozen=True, slots=True)
class Migration:
    """The upgrade from one release to the very next one. ``steps`` is empty for a NOP."""

    source: str
    target: str
    steps: tuple[Step, ...] = ()
    markers: tuple[Marker, ...] = ()
    notices: tuple[Notice, ...] = ()
    holds: tuple[Hold, ...] = ()
    externals: tuple[External, ...] = ()


@dataclass(frozen=True, slots=True)
class Owed:
    """Work reported at the end of a run.

    ``identity`` identifies a notice member for deduplication (notice id, home id,
    member key). It is not part of rendered output. Ordinary obligations omit it.
    ``id`` is an optional reporting identifier, excluded from equality and hashing.
    """

    migration: str  # "<source>__<target>"
    home: str
    kind: str
    message: str
    identity: tuple[str, str, str] | None = field(default=None, kw_only=True, compare=True, repr=False)
    id: str | None = field(default=None, kw_only=True, compare=False, repr=False)


class Reporter(Protocol):
    """Progress sink. Counts always cover the whole run (DESIGN.md section 8)."""

    def run_started(self, total_migrations: int, source: str, target: str) -> None: ...
    def migration_started(
        self, index: int, total: int, source: str, target: str, step_units: int
    ) -> None: ...
    def step_started(self, index: int, total: int, title: str, home: str) -> None: ...
    def step_progress(self, done: int, total: int) -> None: ...
    def step_finished(self, index: int, total: int, *, skipped: bool) -> None: ...
    def committing(self, operations: int) -> None: ...
    def migration_committed(self, index: int, total: int) -> None: ...
    def migration_failed(self, index: int, total: int, error: str) -> None: ...
    def recovered(self, source: str, target: str, outcome: Literal["rolled-back", "completed"]) -> None: ...
    def run_finished(self, completed: int, total: int, owed: Sequence[Owed]) -> None: ...
