"""Bring another agent's setup into a Hermes profile from a running CLI command."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from .services import CuratedMemory

__all__ = ["ImportOutcome", "ImportService", "ImportStatus", "ImportTarget", "InstalledSkill", "MemoryImport"]

ImportStatus = Literal["added", "replaced", "unchanged", "conflict", "refused"]
"""What happened to one item, or would happen in a dry run."""


@dataclass(frozen=True, slots=True)
class ImportOutcome:
    """The result for one item.

    `conflict`: something else is there and you did not ask to replace it. `refused`: Hermes does not
    accept the item. `reason` explains both, and names what the security scan flagged in a skill that
    was installed anyway. `backup` is the path of the copy Hermes kept of what it
    replaced, empty in a dry run.
    """

    status: ImportStatus
    reason: str = ""
    backup: str = ""


@dataclass(frozen=True, slots=True)
class MemoryImport:
    """The result of `ImportTarget.add_memories`.

    `outcomes` has one item per entry you passed, in order. `existing` counts the entries saved before.
    `used` is the size of the memory in characters with the added entries, and `limit` its configured
    maximum. `backup` is the path of the copy of the earlier file, if there was one and it changed.
    """

    outcomes: tuple[ImportOutcome, ...]
    existing: int
    limit: int
    used: int
    backup: str = ""


@dataclass(frozen=True, slots=True)
class InstalledSkill:
    """A skill folder of a profile. `category` is empty for a skill outside any category.

    `files` maps each file's path inside the folder, with `/` separators, to the SHA-256 of its
    content in hexadecimal. The digest is empty for a file Hermes cannot read.
    """

    category: str
    folder: str
    files: Mapping[str, str] = field(default_factory=dict)


class ImportTarget(Protocol):
    """One profile to import into. In a dry run every write only reports what it would do.

    A profile that does not exist yet is always a dry run. Its preview is based on the serving profile,
    which `ImportService.create` clones. Every call raises `RuntimeError` when Hermes cannot read or
    write the profile's files, such as an unreadable `config.yaml`; nothing is replaced then.
    """

    @property
    def name(self) -> str:
        """The profile's name."""
        ...

    @property
    def display_home(self) -> str:
        """The profile's folder as Hermes shows it to the user, such as `~/.hermes/profiles/work`."""
        ...

    @property
    def exists(self) -> bool:
        """Whether the profile existed when you asked for this target."""
        ...

    @property
    def data_dir(self) -> Path:
        """Your plugin's own data folder in that profile. Not created."""
        ...

    def working_folder(self) -> str:
        """The profile's `terminal.cwd`. Empty when unset and for a profile that does not exist yet."""
        ...

    def add_memories(self, store: CuratedMemory, entries: Sequence[str]) -> MemoryImport:
        """Append entries to the profile's `USER.md` or `MEMORY.md`.

        An entry already there is `unchanged`. One that does not fit the configured limit, or that
        Hermes' content scan rejects, is `refused`; the others are still added.
        """
        ...

    def set_persona(self, text: str, *, overwrite: bool = False, same_if_contains: str = "") -> ImportOutcome:
        """Make *text* the profile's `SOUL.md`.

        An empty persona or an unedited Hermes default is replaced. One the user wrote is a `conflict`
        unless you pass `overwrite`. The result is `unchanged` when the persona already contains
        `same_if_contains`.
        """
        ...

    def skills(self) -> tuple[InstalledSkill, ...]:
        """The skill folders in the profile."""
        ...

    def install_skill(
        self, category: str, folder: str, staged: str, *, replace: bool = False, category_note: str = "",
    ) -> ImportOutcome:
        """Install the skill folder at *staged* as `category/folder`.

        Prepare the folder below your own `Services.data_dir`, with a `SKILL.md` and without links.
        Hermes copies it, scans it and leaves your copy alone. A skill the scan finds `dangerous` is
        `refused`. One it marks `caution` is installed, with the findings in `reason`. A different skill
        already there is a `conflict` unless you pass `replace`. One the Skills Hub installed always is, and
        so is a skill with a name that another skill of the profile already uses. `category_note` describes a category that has no description yet.
        """
        ...


class ImportService(Protocol):
    """Import into this machine's profiles. Usable only while the CLI command it was given to runs.

    Call it from the handler's own thread.
    """

    def target(self, name: str | None = None, *, planned: bool = False, dry_run: bool = False) -> ImportTarget:
        """The named profile, or the serving profile for `None`.

        Raises `FileNotFoundError` for a profile that does not exist, unless you pass `planned` to
        preview it. Raises `ValueError` for a name no profile can have.
        """
        ...

    def create(self, name: str) -> ImportTarget:
        """Create a profile as a clone of the serving one, without its messaging channels.

        Raises `FileExistsError` when the name is taken and `ValueError` when it is not allowed. Raises
        `RuntimeError` when Hermes is set to use a gateway that does not serve this machine's profiles.
        """
        ...
