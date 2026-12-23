"""The public engine surface: the only engine module a migration imports.

Contract and rationale: ``upgrade-tool/docs/DESIGN.md`` sections 4 to 6 and 8. This module defines
shapes only; the engine implements the protocols.
"""

import sqlite3
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

type Scope = Literal["root", "each-home"]


class UpgradeError(Exception):
    """Base class for every error the tool raises on purpose."""


class VerificationError(UpgradeError):
    """A staged result is not what the target release would have produced."""


class ReadOnlyViewError(UpgradeError):
    """A write was attempted through a read-only view (inside ``needed`` or a marker)."""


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

    def store_exists(self, rel: str) -> bool:
        """Whether a SQLite store's main file exists. Never stages it."""
        ...

    def store_reader(self, rel: str) -> sqlite3.Connection:
        """A read-only connection to a store, reflecting the overlay.

        The engine never opens an original with a connection that can write to it or to its
        sidecars; it owns closing the connection.
        """
        ...

    # Writes (transaction only).
    def writable(self, rel: str) -> Path:
        """The staged copy of an existing file, copied on first call, for in-place edits."""
        ...

    def create(self, rel: str) -> Path:
        """A staged path for a file that does not exist yet; parents are created."""
        ...

    def write_bytes(self, rel: str, data: bytes) -> None: ...
    def write_text(self, rel: str, text: str) -> None:
        """Replace or create a UTF-8 text file, keeping an existing file's BOM and newline style."""
        ...

    def remove(self, rel: str) -> None:
        """Delete a file or a directory tree at commit; a missing path is an error."""
        ...

    def move(self, src: str, dst: str) -> None:
        """Rename within this home at commit; ``dst`` must not exist."""
        ...

    def copy(self, src: str, dst: str) -> None:
        """Create ``dst`` as a byte-for-byte copy of the file ``src``; ``dst`` must not exist.

        A verbatim copy is exempt from the engine's parse check: it is as well-formed as its source.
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

    def location(self, rel: str = "") -> str:
        """The real absolute path this entry has (or would have) in the installation, symlinks resolved.

        Never a staging path. For comparing with absolute paths recorded in the data; never for I/O.
        """
        ...

    def discard(self, rel: str) -> None:
        """Abandon the staged file at rel, following links as writable does.

        Close its staged store connection and unhide its original sidecars. Other
        staged files (including copied backups) remain. An unstaged file is a no-op;
        a structurally edited stage cannot be discarded independently.
        """
        ...

    def store(self, rel: str) -> sqlite3.Connection:
        """A read-write connection to the staged copy of a store (created when missing).

        The connection is in autocommit mode with ``foreign_keys`` off; the step manages its own
        transactions. The engine checkpoints and closes it before verification.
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

    def owe(self, kind: str, message: str) -> None:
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
    """One unit of a migration. See DESIGN.md section 5 for the rules a step obeys."""

    id: str
    title: str
    scope: Scope
    needed: Callable[[StepContext], bool]
    apply: Callable[[StepContext], None]
    verify: Callable[[StepContext], None] | None = None
    # Home-relative path this step changes. When a marker proves that datum is at a level later
    # than the migration's target, the engine skips the step for it (DESIGN.md rule 6).
    datum: str | None = None


@dataclass(frozen=True, slots=True)
class Notice:
    """Work of the target release that only Hermes itself can do, reported even when no step runs.

    ``applies`` is read-only and sees the home as the migration's steps left it. A notice is not
    work for the tool: it never makes a migration needed and is not counted as a step.
    """

    id: str
    scope: Scope
    kind: str = ""
    message: str = ""
    applies: Callable[[HomeView], bool] | None = None
    # Alternative to kind/message/applies for notices that name rows: yields (kind, message) pairs
    # for the context's home. Read-only; messages must not contain secrets or data bytes.
    entries: Callable[[StepContext], Iterable[tuple[str, str]]] | None = None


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
    """Work left to Hermes itself, reported at the end of a run."""

    migration: str  # "<source>__<target>"
    home: str
    kind: str
    message: str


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
