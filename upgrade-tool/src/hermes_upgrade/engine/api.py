"""The public engine surface: the only engine module a migration imports.

Contract and rationale: ``upgrade-tool/docs/DESIGN.md`` sections 4 to 6 and 8. This module defines
shapes only; the engine implements the protocols.
"""

import sqlite3
from collections.abc import Callable, Iterator, Sequence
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

    def progress(self, done: int, total: int) -> None:
        """Report progress inside a long step. Cheap; call it as often as convenient."""
        ...

    def owe(self, kind: str, message: str) -> None:
        """Record work only Hermes itself can do (it needs release files or the network)."""
        ...


@dataclass(frozen=True, slots=True)
class Marker:
    """Evidence that data was written by a migration's target release or a later one."""

    id: str
    description: str
    scope: Scope
    present: Callable[[HomeView], bool]
    datum: str | None = None  # home-relative path the marker speaks about; None = the whole home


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
    kind: str
    message: str
    applies: Callable[[HomeView], bool]


@dataclass(frozen=True, slots=True)
class Migration:
    """The upgrade from one release to the very next one. ``steps`` is empty for a NOP."""

    source: str
    target: str
    steps: tuple[Step, ...] = ()
    markers: tuple[Marker, ...] = ()
    notices: tuple[Notice, ...] = ()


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
