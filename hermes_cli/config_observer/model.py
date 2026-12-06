"""Value types of the config observer: snapshots, outcomes, diagnostics, budgets, freezing.

A snapshot is ``(scope, deployment, token, deeply frozen effective document, diagnostics)``; an
outcome is ``Ready(snapshot)`` or ``Unavailable(reason, diagnostics)``. Diagnostics carry only
allowlisted codes, a layer and an optional line/column: never exception text, document content,
env values or names the document controls. Nothing here does I/O, logs or keeps caches.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

# Version of the evaluation rules a token was made under; bump when they change.
# 2: unbuildable values, scalar text reached and ``${VAR}`` substitution bytes are typed refusals;
# diagnostics are a set.
# 3: observer-local YAML parsing preserves warningful values without any warning emission.
# 4: that parsing follows the writer's C-then-pure order and version handling; a float exponent
# without mantissa digits is refused, as the writer refuses it.
POLICY_VERSION = 4


class Layer(str, Enum):
    USER = "user"
    MANAGED = "managed"
    DEPLOYMENT = "deployment"
    PUBLISHED = "published"


class Severity(str, Enum):
    ERROR = "error"
    NOTE = "note"


class Code(str, Enum):
    """Allowlisted diagnostic codes (the only diagnostic text a snapshot carries)."""
    UNREADABLE = "unreadable"
    ENCODING = "encoding"
    YAML_SYNTAX = "yaml_syntax"
    YAML_DUPLICATE_KEY = "yaml_duplicate_key"
    YAML_VALUE = "yaml_value"                    # a scalar or key the loader cannot build
    ROOT_NOT_MAPPING = "root_not_mapping"
    BYTES_EXCEEDED = "bytes_exceeded"
    EXPANDED_BYTES_EXCEEDED = "expanded_bytes_exceeded"  # scalar text reached / ${VAR} bytes inserted
    NODES_EXCEEDED = "nodes_exceeded"
    DEPTH_EXCEEDED = "depth_exceeded"
    ALIASES_EXCEEDED = "aliases_exceeded"
    CYCLE = "cycle"
    UNSUPPORTED_TYPE = "unsupported_type"
    UNSUPPORTED_VALUE = "unsupported_value"      # a value the evaluation's value functions cannot process
    INPUT_CHANGED = "input_changed"
    DEPLOYMENT_NOT_FILE = "deployment_not_file"
    ENV_REF_UNSET = "env_ref_unset"
    ENV_REF_NON_ENV_SOURCE = "env_ref_non_env_source"
    MODEL_KEY_DISCARDED = "model_key_discarded"


class Reason(str, Enum):
    """Why there is no snapshot. Public-safe: a fixed vocabulary, no detail."""
    USER_INVALID = "user_invalid"
    USER_UNREADABLE = "user_unreadable"
    MANAGED_INVALID = "managed_invalid"
    MANAGED_UNREADABLE = "managed_unreadable"
    BUDGET_EXCEEDED = "budget_exceeded"
    UNSUPPORTED_DOCUMENT = "unsupported_document"
    INPUTS_CHANGED = "inputs_changed"
    DEPLOYMENT_NOT_FILE = "deployment_not_file"
    DEPLOYMENT_MISMATCH = "deployment_mismatch"
    PUBLISHED_COLD = "published_cold"
    PUBLISHED_INVALIDATED = "published_invalidated"
    PUBLISHED_REVOKED = "published_revoked"
    PUBLISHED_EXPIRED = "published_expired"
    PUBLISH_FAILED = "publish_failed"
    FOREIGN_PROCESS = "foreign_process"


@dataclass(frozen=True)
class Diagnostic:
    code: Code
    layer: Layer
    severity: Severity = Severity.ERROR
    line: Optional[int] = None
    column: Optional[int] = None


@dataclass(frozen=True)
class Budget:
    """Upper bounds for one layer: raw bytes, nodes of the expanded tree (keys and scalars count;
    an aliased container counts each time it is reached), nesting depth (the root is depth 1) and
    repeated container references (aliases). ``max_bytes`` also bounds the scalar text the layer
    reaches (str characters and bytes, counted at every reach, so a scalar alias counts each time;
    an alias-free document never reaches more than its raw bytes) and, separately, the bytes its
    ``${VAR}`` substitutions insert. No defaults: the values are the owner's decision."""
    max_bytes: int
    max_nodes: int
    max_depth: int
    max_aliases: int

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_nodes", "max_depth", "max_aliases"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Budget.{name} must be a positive int")


@dataclass(frozen=True)
class ScopeIdentity:
    """The authorized profile: its resolved home key and canonical profile id."""
    home_key: str
    profile: str


@dataclass(frozen=True)
class DeploymentDescriptor:
    """Which config deployment a snapshot belongs to: backend kind, the validated plane origin (with
    path prefix, no user info) and instance id. Never a bearer, credential or secret digest."""
    kind: str
    origin: str
    instance: str


@dataclass(frozen=True)
class SnapshotToken:
    """Opaque identity of one snapshot. Equal tokens mean the same snapshot (``serial`` is unique per
    process); ``layers`` holds the owner-known generation of the inputs (file signatures, or the
    published generation and its slot serial). Never derived from secret values."""
    source: str
    scope: ScopeIdentity
    deployment: DeploymentDescriptor
    layers: tuple
    env_generation: int
    policy_version: int
    serial: int


@dataclass(frozen=True)
class ConfigSnapshot:
    scope: ScopeIdentity
    deployment: DeploymentDescriptor
    token: SnapshotToken
    document: Mapping[str, Any]
    diagnostics: tuple
    env_generation: int
    deadline: Optional[float]


@dataclass(frozen=True)
class Ready:
    snapshot: ConfigSnapshot


@dataclass(frozen=True)
class Unavailable:
    reason: Reason
    diagnostics: tuple = ()


SnapshotOutcome = Ready | Unavailable


class ObserverConfigUnavailable(Exception):
    """No valid config snapshot. Catchable on purpose (never a ``SystemExit``). Provisional: where it
    sits in the persistence/HTTP error taxonomy is still the owners' decision."""

    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def require(outcome: SnapshotOutcome) -> ConfigSnapshot:
    """The snapshot of a ``Ready`` outcome, else :class:`ObserverConfigUnavailable`."""
    if isinstance(outcome, Ready):
        return outcome.snapshot
    raise ObserverConfigUnavailable(outcome.reason)


_SERIALS = itertools.count(1)


def new_serial() -> int:
    return next(_SERIALS)


class FrozenList(tuple):
    """A frozen YAML sequence (a list before freezing), told apart from a frozen tuple."""
    __slots__ = ()


def freeze(obj: Any) -> Any:
    """Deeply immutable copy of a document already checked by ``evaluate.measure`` (acyclic,
    bounded depth, admitted types): mappings become read-only proxies over private dicts, lists
    :class:`FrozenList`, tuples tuples, sets frozensets; scalars are immutable already."""
    if isinstance(obj, dict):
        return MappingProxyType({freeze(k): freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return FrozenList(freeze(item) for item in obj)
    if isinstance(obj, tuple):
        return tuple(freeze(item) for item in obj)
    if isinstance(obj, (set, frozenset)):
        return frozenset(freeze(item) for item in obj)
    return obj


def thaw(obj: Any) -> Any:
    """A private mutable copy of a frozen document, with the original container shapes."""
    if isinstance(obj, Mapping):
        return {thaw(k): thaw(v) for k, v in obj.items()}
    if isinstance(obj, FrozenList):
        return [thaw(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(thaw(item) for item in obj)
    if isinstance(obj, frozenset):
        return {thaw(item) for item in obj}
    return obj


def finite_positive(value: float, name: str) -> float:
    """*value* as a float when it is finite and > 0, else ``ValueError`` naming *name*."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0")
    return float(value)
