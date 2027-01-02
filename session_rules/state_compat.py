"""Saved-state compatibility: whether a Hermes build may take over a profile store another build left.

A build that cannot read some saved state in a store must not become its owner: its recovery and dispatch would
drop, replay or misread that work. A build cannot probe for state it does not know, so a feature whose saved state an
older build cannot interpret must declare it with a marker, the ``state_meta`` key ``FEATURE_MARKER_PREFIX + <name>``,
written in the transaction that stores that state and deleted once the state has drained, and must add ``<name>`` to
``STATE_FEATURES``. The takeover refuses a marker naming a feature outside the running build's ``STATE_FEATURES`` and
a writer stamp (``WRITER_KEY``, the release that last took the store over) it cannot parse.

Standard library and the persistence contract's error classes only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from persistence.core.errors import AuthorityRefusal

FEATURE_MARKER_PREFIX = "state_compat.feature.v1."
WRITER_KEY = "state_compat.writer.v1"
REFUSAL_REASON = "incompatible_saved_state"

# The saved-state features this build reads; a marker naming one of them never blocks its takeover.
STATE_FEATURES = frozenset({
    "worker_execution",    # a registered, running or unknown worker execution
    "worker_receipt",      # a receipt journaled by a worker that has not settled
    "admission_pending",   # a queued or started admission
    "admission_unknown",   # an admission whose owner died before its terminal commit
    "async_delegation",    # a running delegation or a report still owed to its parent
    "resumable_subagent",  # a running, claimed or resumable subagent record
    "terminal_worker",     # a terminal-admission worker record
    "deferred_pick",       # a model or reasoning pick waiting for a turn boundary
    "queued_replacement",  # an edit of a queued input awaiting its admission
    "viewer_close",        # a viewer close waiting for its session to settle
})


class CompatStatus(str, Enum):
    COMPATIBLE = "compatible"
    INCOMPATIBLE_DOWNGRADE = "incompatible_downgrade"
    INCOMPATIBLE_UPGRADE = "incompatible_upgrade"
    UNVERIFIED = "unverified"


@dataclass(frozen=True, slots=True)
class StateRelease:
    """A build's saved-state identity: ``version`` labels it, ``schema_version`` orders it, ``features`` it reads."""

    version: str
    schema_version: int
    features: frozenset[str]

    def to_record(self) -> dict:
        return {"version": self.version, "schema_version": self.schema_version, "features": sorted(self.features)}


def release_for(schema_version: int, features: frozenset[str]) -> StateRelease:
    """Canonical saved-state identity; its version changes with the schema and with the feature set."""
    digest = hashlib.sha256(",".join(sorted(features)).encode()).hexdigest()[:8]
    return StateRelease(f"state-{schema_version}+{digest}", schema_version, features)


@dataclass(frozen=True, slots=True)
class CompatVerdict:
    source_version: str
    target_version: str
    status: CompatStatus
    blocking_features: tuple[str, ...]
    reason: str


class IncompatibleSavedState(AuthorityRefusal):
    """The takeover refused the store's saved state and its write was rolled back; ``verdict`` says why. Compare
    ``reason``: the text also names the status and its detail."""

    def __init__(self, verdict: CompatVerdict) -> None:
        super().__init__(REFUSAL_REASON, field="saved_state", detail=f"{verdict.status.value}: {verdict.reason}")
        self.verdict = verdict

    def __str__(self) -> str:
        return f"{self.reason} ({self.field}): {self.detail}"


def declared_features(keys: Iterable[str]) -> frozenset[str]:
    """Non-string keys and the bare prefix declare nothing."""
    return frozenset(key[len(FEATURE_MARKER_PREFIX):] for key in keys
                     if isinstance(key, str) and key.startswith(FEATURE_MARKER_PREFIX) and len(key) > len(FEATURE_MARKER_PREFIX))


def parse_writer_record(raw: str | bytes | None, *, schema_version: int | None) -> StateRelease | None:
    """The release a store's writer stamp names; without a stamp, the stored schema with no recorded features.
    None when the stamp is present but unreadable (nesting too deep for the decoder included)."""
    if raw is None:
        return StateRelease("unrecorded", schema_version or 0, frozenset())
    try:
        record = json.loads(raw)
        version, schema, features = record["version"], record["schema_version"], record["features"]
    except (TypeError, ValueError, KeyError, RecursionError):
        return None
    if not (isinstance(version, str) and type(schema) is int and isinstance(features, list)
            and all(isinstance(name, str) for name in features)):
        return None
    return StateRelease(version, schema, frozenset(features))


def _direction(source: StateRelease, target: StateRelease) -> CompatStatus:
    if target.schema_version < source.schema_version:
        return CompatStatus.INCOMPATIBLE_DOWNGRADE
    if target.schema_version > source.schema_version:
        return CompatStatus.INCOMPATIBLE_UPGRADE
    return CompatStatus.UNVERIFIED


def assess_state_compatibility(declared: frozenset[str], *, source: StateRelease | None,
                               target: StateRelease) -> CompatVerdict:
    """Whether ``target`` may own a store whose markers declare ``declared`` and which ``source`` last took over
    (None: its stamp is unreadable). Every declared feature ``target`` does not read blocks."""
    if source is None:
        return CompatVerdict("unreadable", target.version, CompatStatus.UNVERIFIED, (),
                             f"saved state could not be read: {WRITER_KEY}")
    blocking = tuple(sorted(declared - target.features))
    if not blocking:
        return CompatVerdict(source.version, target.version, CompatStatus.COMPATIBLE, (),
                             f"{target.version} reads every saved-state feature in use")
    return CompatVerdict(source.version, target.version, _direction(source, target), blocking,
                         f"{target.version} cannot read saved state in use: {', '.join(blocking)}")


def require_compatible(verdict: CompatVerdict) -> CompatVerdict:
    """``verdict`` when it is compatible; else the refusal that carries it."""
    if verdict.status is not CompatStatus.COMPATIBLE:
        raise IncompatibleSavedState(verdict)
    return verdict
