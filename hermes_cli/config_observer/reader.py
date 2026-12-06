"""Bind a persistence reader to ONE config snapshot: its provider and its allowlisted SQLite tuning.

``bind_reader`` requires the outcome once and derives both values from that snapshot's document,
so the backend a reader assembles and the PRAGMAs its connection applies always share one token.
It refuses instead of defaulting: no snapshot raises ``ObserverConfigUnavailable`` with the
outcome's reason; a provider this build does not serve raises ``PROVIDER_UNSUPPORTED`` without
its value. Optional tuning outside the allowlist is ignored, one note per binding, never logged.

Allowlist for this standalone reader (D02): ``cache_size`` -16384..256 (KiB when negative, pages when
positive; at most 16 MiB either way), ``mmap_size`` 0..16 MiB, ``temp_store`` 0..2. Journal,
checkpoint, durability, busy-wait, ``query_only`` and unknown names never become SQL here.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from hermes_cli.config_observer.errors import ObserverConfigUnavailable, require
from hermes_cli.config_observer.model import Code, Diagnostic, Layer, Reason, Severity, SnapshotOutcome, SnapshotToken
from persistence.core.reader_options import ReaderDatabaseOptions

_PROVIDERS = ("sqlite",)
_RANGES = {"cache_size": (-16384, 256), "mmap_size": (0, 16 * 1024 * 1024), "temp_store": (0, 2)}
_IGNORED = Diagnostic(Code.READER_OPTION_IGNORED, Layer.USER, Severity.NOTE)


@dataclass(frozen=True)
class ReaderBinding:
    provider: str
    options: ReaderDatabaseOptions
    token: SnapshotToken
    diagnostics: tuple


def _provider(document: Mapping) -> str:
    section = document.get("persistence")
    value = section.get("provider") if isinstance(section, Mapping) else None
    if not value:
        return "sqlite"
    if type(value) is str and value in _PROVIDERS:
        return value
    raise ObserverConfigUnavailable(Reason.PROVIDER_UNSUPPORTED)


def _option(raw: Any, low: int, high: int) -> Optional[int]:
    """The legacy helper's numeric form (``int(str(raw).strip())`` for str/int/float), bounded; else None."""
    if type(raw) not in (str, int, float):
        return None
    try:
        value = int(str(raw).strip())
    except ValueError:
        return None
    return value if low <= value <= high else None


def _options(document: Mapping) -> tuple[ReaderDatabaseOptions, bool]:
    section = document.get("database")
    if not isinstance(section, Mapping):
        return ReaderDatabaseOptions(None, None, None), False
    values: dict[str, Optional[int]] = {}
    ignored = False
    for name, (low, high) in _RANGES.items():
        raw = section.get(name)
        values[name] = None if raw is None else _option(raw, low, high)
        ignored = ignored or (raw is not None and values[name] is None)
    return ReaderDatabaseOptions(**values), ignored


def bind_reader(outcome: SnapshotOutcome) -> ReaderBinding:
    """Provider + reader options from the one snapshot of *outcome*."""
    snapshot = require(outcome)
    provider = _provider(snapshot.document)
    options, ignored = _options(snapshot.document)
    diagnostics = tuple(snapshot.diagnostics)
    if ignored and _IGNORED not in diagnostics:
        diagnostics += (_IGNORED,)
    return ReaderBinding(provider=provider, options=options, token=snapshot.token, diagnostics=diagnostics)
