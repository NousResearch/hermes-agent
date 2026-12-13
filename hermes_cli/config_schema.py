"""Incremental typed config section schemas (#151791 Step 7).

Each registered :class:`SectionSchema` subclass is the single declarative owner for one section of
``config.yaml``:

- :meth:`SectionSchema.defaults` generates the section's entry in ``DEFAULT_CONFIG`` (zero drift).
- :meth:`SectionSchema.parse` / :meth:`SectionSchema.from_config` produces a **truly immutable**
  typed view (``__setattr__`` raises ``AttributeError``; sequences become tuples; nested mappings
  and :attr:`SectionSchema.unknown` are wrapped in :class:`types.MappingProxyType`).
- Invalid values never crash readers: the field falls back to its declared default and records a
  :class:`SchemaProblem` convertible to :class:`hermes_cli.config_issues.ConfigIssue` for
  ``hermes config check`` / ``hermes doctor``.
- Unrecognized keys are preserved intact in ``unknown`` and round-tripped by :meth:`to_dict`.

Pure leaf module: imports stdlib and :mod:`hermes_cli.config_issues` only (never
``hermes_cli.config``). Sections migrate onto :class:`SectionSchema` incrementally without a
monolithic codegen step.
"""

from __future__ import annotations

import copy
import enum
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, NoReturn, Optional, Self, TypeVar

from hermes_cli.config_issues import ConfigIssue

_BOOL_WORDS: dict[str, bool] = {
    "true": True,
    "yes": True,
    "on": True,
    "false": False,
    "no": False,
    "off": False,
}
_INT_RE = re.compile(r"^\s*[+-]?[0-9]+\s*$", re.ASCII)
_MISSING: Any = object()
_BAD: Any = object()


class FieldKind(enum.Enum):
    """Declared scalar or container kind of a config leaf."""

    TEXT = "text"  # opaque string (ids, URLs, keys): preserves numeric-looking text verbatim
    STR = "str"
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    LIST = "list"
    MAP = "map"
    ANY = "any"


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Declarative specification for one key inside a :class:`SectionSchema`."""

    name: str
    default: Any
    kind: FieldKind
    nullable: bool = False
    false_as_none: bool = False  # e.g. runtime.nofile_soft_limit: false -> None (disabled)
    choices: Optional[frozenset[str]] = None  # lowercase canonical choices for STR/TEXT
    min_value: Optional[int | float] = None
    max_value: Optional[int | float] = None
    secret: bool = False
    doc: str = ""
    hint: str = ""


@dataclass(frozen=True, slots=True)
class SchemaProblem:
    """A validation problem recorded while parsing a config section (non-crashing)."""

    path: str
    expected: str
    found: Any
    message: str
    hint: str = ""
    severity: str = "warning"

    def to_config_issue(self) -> ConfigIssue:
        return ConfigIssue(self.severity, self.message, self.hint)


def _freeze(value: Any) -> Any:
    """Return a deeply immutable copy suitable for read-only section views."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    """Convert frozen view values back into plain mutable YAML-safe containers."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    if isinstance(value, list):
        return [_thaw(v) for v in value]
    return value


def _parse_int(raw: Any) -> Any:
    if isinstance(raw, bool):
        return _BAD
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) and raw.is_integer() else _BAD
    if isinstance(raw, str) and _INT_RE.fullmatch(raw):
        return int(raw.strip())
    return _BAD


def _parse_float(raw: Any) -> Any:
    if isinstance(raw, bool):
        return _BAD
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else _BAD
    if isinstance(raw, str):
        try:
            val = float(raw.strip())
        except ValueError:
            return _BAD
        return val if math.isfinite(val) else _BAD
    return _BAD


def _parse_bool(raw: Any) -> Any:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        word = _BOOL_WORDS.get(raw.strip().lower())
        return _BAD if word is None else word
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    return _BAD


def _parse_kind(kind: FieldKind, raw: Any) -> Any:
    if kind in (FieldKind.TEXT, FieldKind.STR):
        if isinstance(raw, str):
            return raw
        if isinstance(raw, bool):
            return "true" if raw else "false"
        if isinstance(raw, (int, float)) and math.isfinite(raw):
            return str(raw)
        return _BAD
    if kind is FieldKind.INT:
        return _parse_int(raw)
    if kind is FieldKind.FLOAT:
        return _parse_float(raw)
    if kind is FieldKind.BOOL:
        return _parse_bool(raw)
    if kind is FieldKind.LIST:
        return _freeze(raw) if isinstance(raw, (list, tuple)) else _BAD
    if kind is FieldKind.MAP:
        return _freeze(raw) if isinstance(raw, Mapping) else _BAD
    return _freeze(raw)


def _parse_field_value(
    section_path: tuple[str, ...],
    spec: FieldSpec,
    raw: Any,
    problems: list[SchemaProblem],
) -> Any:
    dotted = ".".join((*section_path, spec.name))
    if raw is _MISSING:
        return _freeze(copy.deepcopy(spec.default))
    if raw is None:
        if spec.nullable:
            return None
        return _freeze(copy.deepcopy(spec.default))
    if spec.false_as_none and raw is False:
        return None

    parsed = _parse_kind(spec.kind, raw)
    if parsed is _BAD:
        problems.append(
            SchemaProblem(
                path=dotted,
                expected=spec.kind.value,
                found=raw,
                message=f"{dotted} should be {spec.kind.value}, got {type(raw).__name__} ({raw!r}); using default {spec.default!r}",
                hint=spec.hint or f"Set {dotted} to a valid {spec.kind.value} value in config.yaml",
            )
        )
        return _freeze(copy.deepcopy(spec.default))

    if spec.choices is not None:
        normalized = parsed.strip().lower() if isinstance(parsed, str) else None
        if normalized not in spec.choices:
            allowed = ", ".join(sorted(spec.choices))
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected=f"one of ({allowed})",
                    found=raw,
                    message=f"{dotted} must be one of ({allowed}), got {raw!r}; using default {spec.default!r}",
                    hint=spec.hint or f"Set {dotted} to one of: {allowed}",
                )
            )
            return _freeze(copy.deepcopy(spec.default))
        parsed = normalized

    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        if spec.min_value is not None and parsed < spec.min_value:
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected=f">= {spec.min_value}",
                    found=raw,
                    message=f"{dotted} must be >= {spec.min_value}, got {raw!r}; using default {spec.default!r}",
                    hint=spec.hint or f"Set {dotted} to a number >= {spec.min_value}",
                )
            )
            return _freeze(copy.deepcopy(spec.default))
        if spec.max_value is not None and parsed > spec.max_value:
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected=f"<= {spec.max_value}",
                    found=raw,
                    message=f"{dotted} must be <= {spec.max_value}, got {raw!r}; using default {spec.default!r}",
                    hint=spec.hint or f"Set {dotted} to a number <= {spec.max_value}",
                )
            )
            return _freeze(copy.deepcopy(spec.default))

    return parsed


_REGISTERED_SECTIONS: dict[tuple[str, ...], type[SectionSchema]] = {}


class SectionSchema:
    """Declarative base class for a typed, immutable config section view."""

    SECTION_PATH: ClassVar[tuple[str, ...]] = ()
    FIELDS: ClassVar[tuple[FieldSpec, ...]] = ()

    problems: tuple[SchemaProblem, ...]
    unknown: Mapping[str, Any]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.SECTION_PATH:
            if cls.SECTION_PATH in _REGISTERED_SECTIONS and _REGISTERED_SECTIONS[cls.SECTION_PATH] is not cls:
                raise ValueError(f"Duplicate SectionSchema registration for {cls.SECTION_PATH!r}")
            _REGISTERED_SECTIONS[cls.SECTION_PATH] = cls

    def __setattr__(self, name: str, value: Any) -> NoReturn:
        raise AttributeError(f"{type(self).__name__} is an immutable config section view")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError(f"{type(self).__name__} is an immutable config section view")

    @classmethod
    def field_map(cls) -> dict[str, FieldSpec]:
        return {spec.name: spec for spec in cls.FIELDS}

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        """Return a fresh, caller-owned defaults dict for this section."""
        return {spec.name: copy.deepcopy(spec.default) for spec in cls.FIELDS}

    @classmethod
    def parse(cls, mapping: object) -> Self:
        """Parse *mapping* into a frozen typed view; invalid fields fall back to defaults."""
        view = object.__new__(cls)
        problems: list[SchemaProblem] = []
        if mapping is None:
            source: Mapping[str, Any] = {}
        elif isinstance(mapping, Mapping):
            source = mapping
        else:
            dotted = ".".join(cls.SECTION_PATH)
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected="mapping",
                    found=mapping,
                    message=f"{dotted} should be a YAML mapping, got {type(mapping).__name__}; using defaults",
                    hint=f"Replace {dotted} in config.yaml with a YAML mapping",
                )
            )
            source = {}

        known_names: set[str] = set()
        for spec in cls.FIELDS:
            known_names.add(spec.name)
            raw = source.get(spec.name, _MISSING)
            parsed = _parse_field_value(cls.SECTION_PATH, spec, raw, problems)
            object.__setattr__(view, spec.name, parsed)

        unknown = {str(k): _freeze(v) for k, v in source.items() if k not in known_names}
        object.__setattr__(view, "unknown", MappingProxyType(unknown))
        object.__setattr__(view, "problems", tuple(problems))
        return view

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> Self:
        """Extract :attr:`SECTION_PATH` from a full config tree and parse it."""
        if config is None or not isinstance(config, Mapping):
            return cls.parse(None)
        node: Any = config
        for segment in cls.SECTION_PATH:
            if not isinstance(node, Mapping):
                return cls.parse(None)
            node = node.get(segment)
        return cls.parse(node)

    def to_dict(self) -> dict[str, Any]:
        """Round-trip declared fields + unknown keys back to plain mutable YAML-safe containers."""
        out: dict[str, Any] = {}
        for spec in self.FIELDS:
            out[spec.name] = _thaw(getattr(self, spec.name))
        for key, value in self.unknown.items():
            out[key] = _thaw(value)
        return out

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(
            getattr(self, spec.name) == getattr(other, spec.name) for spec in self.FIELDS
        ) and dict(self.unknown) == dict(other.unknown)

    def __repr__(self) -> str:
        parts = ", ".join(f"{spec.name}={getattr(self, spec.name)!r}" for spec in self.FIELDS)
        return f"{type(self).__name__}({parts})"


# ---- Wave 1 registered sections (single source of truth for DEFAULT_CONFIG) ---------------------


class FallbackSection(SectionSchema):
    SECTION_PATH = ("fallback",)
    FIELDS = (
        FieldSpec(
            "min_switch_reset_seconds",
            0,
            FieldKind.INT,
            min_value=0,
            doc="Stay on a rate-limited primary when its declared reset is sooner than this (0 = off).",
            hint="Set fallback.min_switch_reset_seconds to a non-negative integer (0 disables).",
        ),
    )
    min_switch_reset_seconds: int


class DatabaseSection(SectionSchema):
    SECTION_PATH = ("database",)
    FIELDS = (
        FieldSpec(
            "journal_mode",
            "wal",
            FieldKind.STR,
            choices=frozenset({"wal", "delete"}),
            doc="SQLite journal mode for Hermes DBs ('wal' default; 'delete' for NFS/SMB/virtiofs).",
            hint="Set database.journal_mode to 'wal' or 'delete'.",
        ),
        FieldSpec(
            "wal_autocheckpoint",
            None,
            FieldKind.INT,
            nullable=True,
            min_value=0,
            doc="SQLite WAL autocheckpoint page count (null = SQLite default 1000).",
            hint="Set database.wal_autocheckpoint to a non-negative integer or null.",
        ),
        FieldSpec(
            "journal_size_limit",
            None,
            FieldKind.INT,
            nullable=True,
            min_value=-1,
            doc="SQLite journal_size_limit bytes (null = SQLite default, -1 = unlimited).",
            hint="Set database.journal_size_limit to an integer >= -1 or null.",
        ),
    )
    journal_mode: str
    wal_autocheckpoint: Optional[int]
    journal_size_limit: Optional[int]


class RuntimeSection(SectionSchema):
    SECTION_PATH = ("runtime",)
    FIELDS = (
        FieldSpec(
            "nofile_soft_limit",
            4096,
            FieldKind.INT,
            nullable=True,
            false_as_none=True,
            min_value=0,
            doc="Server-process fd soft limit clamped to hard limit (0/false/null = off).",
            hint="Set runtime.nofile_soft_limit to a non-negative integer, false, or null.",
        ),
        FieldSpec(
            "malloc_arena_max",
            4,
            FieldKind.INT,
            nullable=True,
            false_as_none=True,
            min_value=0,
            doc="glibc MALLOC_ARENA_MAX cap for long-running server processes (0/false/null = off).",
            hint="Set runtime.malloc_arena_max to a non-negative integer, false, or null.",
        ),
    )
    nofile_soft_limit: Optional[int]
    malloc_arena_max: Optional[int]


class SessionSection(SectionSchema):
    SECTION_PATH = ("session",)
    FIELDS = (
        FieldSpec(
            "terminal_continue",
            True,
            FieldKind.BOOL,
            doc="Per-terminal `hermes -c` breadcrumb resume (false = resume globally most-recent).",
            hint="Set session.terminal_continue to true or false.",
        ),
    )
    terminal_continue: bool


class AttachmentsSection(SectionSchema):
    SECTION_PATH = ("attachments",)
    FIELDS = (
        FieldSpec(
            "storage",
            "hermes-home",
            FieldKind.STR,
            choices=frozenset({"hermes-home", "workspace"}),
            doc="Where gateway stages session file attachments ('hermes-home' or 'workspace').",
            hint="Set attachments.storage to 'hermes-home' or 'workspace'.",
        ),
    )
    storage: str


# ---- Registry & validation entrypoints ----------------------------------------------------------

S = TypeVar("S", bound=SectionSchema)


def registered_sections() -> tuple[type[SectionSchema], ...]:
    """All registered :class:`SectionSchema` classes in registration order."""
    return tuple(_REGISTERED_SECTIONS.values())


def section_for_path(path: tuple[str, ...]) -> Optional[type[SectionSchema]]:
    """Return the registered :class:`SectionSchema` for *path*, or ``None``."""
    return _REGISTERED_SECTIONS.get(path)


def field_spec(dotted_path: str) -> Optional[FieldSpec]:
    """Look up a registered :class:`FieldSpec` by dotted key path (e.g. ``'database.journal_mode'``)."""
    parts = tuple(p for p in dotted_path.split(".") if p)
    if len(parts) < 2:
        return None
    schema_cls = _REGISTERED_SECTIONS.get(parts[:-1])
    if schema_cls is None:
        return None
    return schema_cls.field_map().get(parts[-1])


def validate_registered_sections(config: Mapping[str, Any]) -> list[ConfigIssue]:
    """Validate every registered section present in *config* and return :class:`ConfigIssue`s."""
    issues: list[ConfigIssue] = []
    for schema_cls in _REGISTERED_SECTIONS.values():
        view = schema_cls.from_config(config)
        for problem in view.problems:
            issues.append(problem.to_config_issue())
    return issues
