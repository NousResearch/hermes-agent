"""A TEST consumer of the observer capability: a persistence reader binding (not production).

It derives the persistence provider and reader database options from ONE snapshot, so both carry
the same token. It mirrors today's key names (``persistence.provider``, ``database.*``) without
activating ``persistence_assembly`` or ``sqlite_support``; the option allowlist for a real reader
is the SQLite owner's decision. Malformed optional tuning becomes a diagnostic value, never a log.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from hermes_cli.config_observer.errors import require
from hermes_cli.config_observer.model import SnapshotOutcome, SnapshotToken

KNOWN_PROVIDERS = ("sqlite",)
READER_OPTIONS = ("cache_size", "mmap_size", "temp_store")  # test allowlist, pending the SQLite owner


class UnknownProvider(ValueError):
    pass


@dataclass(frozen=True)
class ReaderDatabaseOptions:
    cache_size: Optional[int]
    mmap_size: Optional[int]
    temp_store: Optional[int]


@dataclass(frozen=True)
class ReaderBinding:
    provider: str
    options: ReaderDatabaseOptions
    token: SnapshotToken
    ignored_options: tuple[str, ...]


def _provider(document: Mapping[str, Any]) -> str:
    section = document.get("persistence")
    provider = "sqlite"
    if isinstance(section, Mapping) and section.get("provider"):
        provider = str(section["provider"])
    if provider not in KNOWN_PROVIDERS:
        raise UnknownProvider(provider)
    return provider


def _options(document: Mapping[str, Any]) -> tuple[ReaderDatabaseOptions, tuple[str, ...]]:
    section = document.get("database")
    section = section if isinstance(section, Mapping) else {}
    values: dict[str, Optional[int]] = {}
    ignored: list[str] = []
    for name in READER_OPTIONS:
        raw = section.get(name)
        if raw is None:
            values[name] = None
            continue
        try:
            values[name] = int(str(raw).strip())
        except (TypeError, ValueError):
            values[name] = None
            ignored.append(name)
    return ReaderDatabaseOptions(**values), tuple(ignored)


def bind_reader(outcome: SnapshotOutcome) -> ReaderBinding:
    """Provider + options from the same snapshot; ``ObserverConfigUnavailable`` when there is none."""
    snapshot = require(outcome)
    options, ignored = _options(snapshot.document)
    return ReaderBinding(provider=_provider(snapshot.document), options=options, token=snapshot.token,
                         ignored_options=ignored)
