"""Only same-input replay differences from docs/golden/VOLATILE.md.

Each target identifies its unique incoming pair. No masks apply to a seed itself.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True)
class Column:
    target: str
    stores: tuple[str, ...]
    table: str
    column: str
    reason: str
    where: tuple[str, str] | None = None


STATE = ("state.db", "profiles/fixture/state.db")
COLUMNS = (
    Column("0.21.1", STATE, "state_meta", "value", "uuid.uuid4().hex", ("key", "db_file_generation")),
    Column("0.21.4", ("shared-state.db",), "hosted_room_legacy_imports", "imported_at", "import clock"),
    Column("0.21.6", STATE, "messages", "message_uid", "lower(hex(randomblob(16)))"),
)


@dataclass(frozen=True)
class FileName:
    targets: tuple[str, ...]
    pattern: re.Pattern[str]
    reason: str


BACKUP = FileName(
    ("0.21.3", "0.21.4", "0.21.5", "0.21.6", "0.22.1", "0.22.6", "0.23.1", "0.23.3", "0.23.6", "1.0.0"),
    re.compile(r"(?:profiles/fixture/)?backups/config/config\.yaml\.good\.[0-9]{8}-[0-9]{6}"),
    "Local-clock last-known-good copy; see optional intermediate below for the sole count exception",
)


@dataclass(frozen=True)
class OptionalCopy:
    target: str
    lineage: str
    prefix: str
    reason: str = "One-second destination collision omits the middle of three saves (VOLATILE:167,172)"


OPTIONAL = (
    OptionalCopy("0.21.3", "0.20.0", "backups/config/config.yaml.good"),
    OptionalCopy("0.21.3", "0.20.0", "profiles/fixture/backups/config/config.yaml.good"),
    OptionalCopy("0.21.3", "0.21.2", "profiles/fixture/backups/config/config.yaml.good"),
)


@dataclass(frozen=True)
class TextField:
    targets: tuple[str, ...]
    path: str
    pattern: re.Pattern[str]
    reason: str


# Capture only the scalar tokens. Neither JSON reserialization nor stripping
# entire lines is acceptable: punctuation, whitespace and adjacent fields matter.
INSTALL = TextField(("0.20.4",), "install_id", re.compile(r"\A([0-9a-f]{32})(?=\n?\Z)"), "Initial UUID hex")
AUTH = TextField(
    ("0.23.2",),
    "auth.json",
    re.compile(r'^  "updated_at": ("[^"\r\n]*")', re.MULTILINE),
    "Root JSON /updated_at at auth save, VOLATILE:166,171",
)
SKILL = TextField(
    (
        "0.21.4",
        "0.21.5",
        "0.21.6",
        "0.21.7",
        "0.22.0",
        "0.22.2",
        "0.22.1",
        "0.22.3",
        "0.22.4",
        "0.22.5",
        "0.22.6",
        "0.22.7",
        "0.23.0",
        "0.23.1",
        "0.23.2",
        "0.23.3",
        "0.23.4",
        "0.23.5",
        "0.23.6",
        "1.0.0",
        "1.0.1",
        "1.0.2",
    ),
    ".skills_prompt_snapshot.json",
    re.compile(
        r'^  "manifest": \{\n    "fixture/SKILL\.md": \[\n(?:      [0-9]+,\n){2}'
        r"      ([0-9]+),\n      ([0-9]+)(?=,?\n)",
        re.MULTILINE,
    ),
    "Extraction inode and ctime_ns at /manifest/fixture~1SKILL.md/{2,3}, VOLATILE:164-165,169-170",
)


@dataclass(frozen=True)
class Generated:
    """A creation-time contract, not permission to ignore subsequent changes."""

    path: str
    validator: str
    pointer: str = ""
    table: str = ""
    column: str = ""
    key: str = ""
    pragma: str = ""

    def valid(self, value: object, run: tuple[datetime, datetime] | None = None) -> bool:
        if self.validator == "positive integer":
            return type(value) is int and value > 0
        if not isinstance(value, str):
            return False
        if self.validator == "RFC3339 UTC within run":
            if not run or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)", value):
                return False
            try:
                instant = datetime.fromisoformat(value)
            except ValueError:
                return False
            return run[0] <= instant <= run[1]
        if self.validator == "UUID hex":
            return bool(re.fullmatch("[a-f0-9]{32}", value))
        try:
            token = UUID(value)
        except ValueError:
            return False
        return token.version == 4 and value == (token.hex if self.validator == "UUID4 hex" else str(token))


STATE_GENERATORS = {
    "db_file_generation": "UUID4 hex",
    "store_instance_id": "UUID4",
    "store_created_at_utc": "RFC3339 UTC within run",
}
