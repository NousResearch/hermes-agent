"""Only same-input replay differences from docs/golden/VOLATILE.md.

Each target identifies its unique incoming pair. No masks apply to a seed itself.
"""

import re
from dataclasses import dataclass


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
    "Local-clock last-known-good copy; only the timestamp, not mode, multiplicity or contents",
)
