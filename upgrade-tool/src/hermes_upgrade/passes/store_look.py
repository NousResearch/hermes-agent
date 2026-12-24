"""One look at the journal mode in a store's header, for every opener that decides by them.

A look that fails says nothing about the store: it is never read as "rollback mode" or "absent".
Openers ask only when the answer decides something, and leave a member they could not observe
untouched and reported once (``api.Refused``) while the pair goes on. Only a look at an original fails
that way (``unobserved``): a failure at the pair's own stage, or of a read grant that could not be
made, keeps its cause and rolls the pair back.
"""

from typing import Literal, Never

from hermes_upgrade.engine.api import HomeView

UNOBSERVED = "stored files could not be inspected"

type JournalMode = Literal["rollback", "wal", "unknown"]


class StoreUnobserved(Exception):
    """A fact this member's outcome depends on could not be observed."""


def unobserved(home: HomeView, exc: Exception, key: str) -> Never:
    """``StoreUnobserved`` for a failed look at the original at ``key``; the tool's own error as it is."""
    if home.own_failure(exc, key):
        raise exc
    raise StoreUnobserved from exc


def may_exist(home: HomeView, key: str) -> bool:
    """Whether a store file is at ``key``; one that cannot be looked at is a member, never "absent"."""
    try:
        info = home.info(key)
    except (OSError, ValueError):
        return True
    return info is not None and info.kind == "file"


def read_header(home: HomeView, key: str, size: int = 20) -> bytes:
    """The first bytes of an existing main file."""
    try:
        return home.read_prefix(key, size)
    except (OSError, ValueError) as exc:
        unobserved(home, exc, key)


def journal_mode(home: HomeView, key: str) -> JournalMode:
    """The journal mode an existing main file's header records (an empty file is not in WAL mode)."""
    try:
        header = read_header(home, key)
    except StoreUnobserved:
        return "unknown"
    return "wal" if header[18:20] == b"\x02\x02" else "rollback"


def switches_to_wal(home: HomeView, key: str) -> bool:
    """Whether an opener that sets ``journal_mode=WAL`` changes this existing store."""
    if (mode := journal_mode(home, key)) == "unknown":
        raise StoreUnobserved
    return mode == "rollback"
