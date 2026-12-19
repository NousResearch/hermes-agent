"""Incremental typed config section schemas (#151791 Step 7).

Each registered :class:`SectionSchema` subclass is the single declarative owner for one section of
``config.yaml``:

- :meth:`SectionSchema.defaults` generates the section's entry in ``DEFAULT_CONFIG`` (zero drift).
- :meth:`SectionSchema.parse` / :meth:`SectionSchema.from_config` produces a **deeply immutable**
  typed view (``__setattr__`` raises ``AttributeError``; sequences become tuples; nested mappings,
  :attr:`SectionSchema.unknown`, and :attr:`SchemaProblem.found` are frozen).
- Invalid values never crash readers: each field resolves to its declared fallback (default, or
  ``invalid_value`` for fail-open sections like ``runtime``) and records a :class:`SchemaProblem`
  surfaced by :func:`hermes_cli.config.validate_config_structure`.
- Unrecognized keys are preserved with their original keys in ``unknown``.

Pure leaf module: imports stdlib and :mod:`hermes_cli.config_issues` only (never
``hermes_cli.config``). Sections migrate onto :class:`SectionSchema` incrementally alongside
their runtime readers, without a monolithic codegen step.
"""

from __future__ import annotations

import copy
import enum
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, NoReturn, Optional, Self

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
_USE_DEFAULT: Any = object()


class FieldKind(enum.Enum):
    """Declared scalar or container kind of a config leaf."""

    STR = "str"
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    LIST = "list"
    MAP = "map"


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Declarative specification for one key inside a :class:`SectionSchema`."""

    name: str
    default: Any
    kind: FieldKind
    nullable: bool = False
    false_as_none: bool = False  # e.g. runtime.nofile_soft_limit: false -> None (disabled)
    strict_type: bool = False  # reject string/float coercion (e.g. runtime.* ints)
    invalid_value: Any = _USE_DEFAULT  # fallback when invalid (_USE_DEFAULT -> spec.default)
    choices: Optional[frozenset[str]] = None  # lowercase canonical choices for STR
    aliases: tuple[tuple[Any, Any], ...] = ()  # exact-type/value raw rewrites (e.g. YAML 1.1 False -> "off")
    min_value: Optional[int | float] = None
    max_value: Optional[int | float] = None
    clamp_min: bool = False  # clamp < min_value to min_value (still records a warning)
    allow_digit_separators: bool = False  # accept single '_' between digits in string ints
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
    """Return a deeply immutable copy suitable for read-only section views and diagnostics."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze(v) for v in value)
    return value


def _parse_int(raw: Any, *, strict_type: bool = False) -> Any:
    if isinstance(raw, bool):
        return _BAD
    if isinstance(raw, int):
        return raw
    if strict_type:
        return _BAD
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) and raw.is_integer() else _BAD
    if isinstance(raw, str) and _INT_RE.fullmatch(raw):
        try:
            return int(raw.strip())
        except ValueError:  # e.g. exceeds sys.get_int_max_str_digits()
            return _BAD
    return _BAD


def _parse_float(raw: Any) -> Any:
    if isinstance(raw, bool):
        return _BAD
    if isinstance(raw, int):
        try:
            val = float(raw)
        except OverflowError:
            return _BAD
        return val if math.isfinite(val) else _BAD
    if isinstance(raw, float):
        return raw if math.isfinite(raw) else _BAD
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


def _parse_kind(kind: FieldKind, raw: Any, *, strict_type: bool = False) -> Any:
    if kind is FieldKind.STR:
        if isinstance(raw, str):
            return raw
        if strict_type:
            return _BAD
        if isinstance(raw, bool):
            return "true" if raw else "false"
        if isinstance(raw, int):
            return str(raw)
        if isinstance(raw, float) and math.isfinite(raw):
            return str(raw)
        return _BAD
    if kind is FieldKind.INT:
        return _parse_int(raw, strict_type=strict_type)
    if kind is FieldKind.FLOAT:
        return _parse_float(raw)
    if kind is FieldKind.BOOL:
        return _parse_bool(raw)
    if kind is FieldKind.LIST:
        return _freeze(raw) if isinstance(raw, (list, tuple)) else _BAD
    return _freeze(raw) if isinstance(raw, Mapping) else _BAD


def _fallback_for(spec: FieldSpec) -> tuple[Any, str]:
    if spec.invalid_value is _USE_DEFAULT:
        val = _freeze(copy.deepcopy(spec.default))
        return val, f"using default {spec.default!r}"
    val = _freeze(copy.deepcopy(spec.invalid_value))
    return val, "disabling" if val is None else f"using {val!r}"


def _parse_field_value(
    section_path: tuple[str, ...],
    spec: FieldSpec,
    raw: Any,
    problems: list[SchemaProblem],
) -> Any:
    if raw is _MISSING:
        return _freeze(copy.deepcopy(spec.default))
    alias_value = raw.strip() if spec.kind is FieldKind.BOOL and isinstance(raw, str) else raw
    for alias_raw, alias_target in spec.aliases:
        if type(alias_value) is type(alias_raw) and alias_value == alias_raw:
            raw = alias_target
            break
    if raw is None:
        if spec.nullable:
            return None
        return _freeze(copy.deepcopy(spec.default))
    if spec.false_as_none and raw is False:
        return None

    value = raw
    if spec.allow_digit_separators and isinstance(raw, str):
        value = re.sub(r"(?<=[0-9])_(?=[0-9])", "", raw)
    parsed = _parse_kind(spec.kind, value, strict_type=spec.strict_type)
    if parsed is _BAD:
        dotted = ".".join((*section_path, spec.name))
        fallback, action = _fallback_for(spec)
        problems.append(
            SchemaProblem(
                path=dotted,
                expected=spec.kind.value,
                found=_freeze(raw),
                message=f"{dotted} should be {spec.kind.value}, got {type(raw).__name__} ({raw!r}); {action}",
                hint=spec.hint or f"Set {dotted} to a valid {spec.kind.value} value in config.yaml",
            )
        )
        return fallback

    if spec.choices is not None:
        normalized = parsed.strip().lower() if isinstance(parsed, str) else None
        if normalized not in spec.choices:
            dotted = ".".join((*section_path, spec.name))
            allowed = ", ".join(sorted(spec.choices))
            fallback, action = _fallback_for(spec)
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected=f"one of ({allowed})",
                    found=_freeze(raw),
                    message=f"{dotted} must be one of ({allowed}), got {raw!r}; {action}",
                    hint=spec.hint or f"Set {dotted} to one of: {allowed}",
                )
            )
            return fallback
        parsed = normalized

    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        if spec.min_value is not None and parsed < spec.min_value:
            dotted = ".".join((*section_path, spec.name))
            if spec.clamp_min:
                fallback = int(spec.min_value) if spec.kind is FieldKind.INT else float(spec.min_value)
                action = f"clamping to {fallback!r}"
            else:
                fallback, action = _fallback_for(spec)
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected=f">= {spec.min_value}",
                    found=_freeze(raw),
                    message=f"{dotted} must be >= {spec.min_value}, got {raw!r}; {action}",
                    hint=spec.hint or f"Set {dotted} to a number >= {spec.min_value}",
                )
            )
            return fallback
        if spec.max_value is not None and parsed > spec.max_value:
            dotted = ".".join((*section_path, spec.name))
            fallback, action = _fallback_for(spec)
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected=f"<= {spec.max_value}",
                    found=_freeze(raw),
                    message=f"{dotted} must be <= {spec.max_value}, got {raw!r}; {action}",
                    hint=spec.hint or f"Set {dotted} to a number <= {spec.max_value}",
                )
            )
            return fallback

    return parsed


_REGISTERED_SECTIONS: dict[tuple[str, ...], type[SectionSchema]] = {}


class SectionSchema:
    """Declarative base class for a typed, deeply immutable config section view."""

    SECTION_PATH: ClassVar[tuple[str, ...]] = ()
    FIELDS: ClassVar[tuple[FieldSpec, ...]] = ()

    problems: tuple[SchemaProblem, ...]
    unknown: Mapping[Any, Any]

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
    def defaults(cls) -> dict[str, Any]:
        """Return a fresh, caller-owned defaults dict for this section."""
        return {spec.name: copy.deepcopy(spec.default) for spec in cls.FIELDS}

    @classmethod
    def parse(cls, mapping: object) -> Self:
        """Parse *mapping* into a deeply immutable typed view; invalid fields record problems."""
        view = object.__new__(cls)
        problems: list[SchemaProblem] = []
        if mapping is None:
            source: Mapping[Any, Any] = {}
        elif isinstance(mapping, Mapping):
            source = mapping
        else:
            dotted = ".".join(cls.SECTION_PATH)
            problems.append(
                SchemaProblem(
                    path=dotted,
                    expected="mapping",
                    found=_freeze(mapping),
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

        unknown = {k: _freeze(v) for k, v in source.items() if k not in known_names}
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

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(
            getattr(self, spec.name) == getattr(other, spec.name) for spec in self.FIELDS
        ) and dict(self.unknown) == dict(other.unknown)

    def __repr__(self) -> str:
        parts = ", ".join(f"{spec.name}={getattr(self, spec.name)!r}" for spec in self.FIELDS)
        return f"{type(self).__name__}({parts})"


# ---- Wave 1 registered sections (single owner for DEFAULT_CONFIG + live readers) ----------------


class FallbackSection(SectionSchema):
    SECTION_PATH = ("fallback",)
    FIELDS = (
        FieldSpec(
            "min_switch_reset_seconds",
            0,
            FieldKind.FLOAT,
            min_value=0,
            hint="Set fallback.min_switch_reset_seconds to a non-negative number (0 disables).",
        ),
    )
    min_switch_reset_seconds: float


class DatabaseSection(SectionSchema):
    SECTION_PATH = ("database",)
    FIELDS = (
        FieldSpec(
            "journal_mode",
            "wal",
            FieldKind.STR,
            choices=frozenset({"wal", "delete"}),
            hint="Set database.journal_mode to 'wal' or 'delete'.",
        ),
        FieldSpec(
            "wal_autocheckpoint",
            None,
            FieldKind.INT,
            nullable=True,
            hint="Set database.wal_autocheckpoint to an integer or null.",
        ),
        FieldSpec(
            "journal_size_limit",
            None,
            FieldKind.INT,
            nullable=True,
            hint="Set database.journal_size_limit to an integer or null.",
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
            strict_type=True,
            invalid_value=None,
            min_value=0,
            hint="Set runtime.nofile_soft_limit to a non-negative integer, false, or null.",
        ),
        FieldSpec(
            "malloc_arena_max",
            4,
            FieldKind.INT,
            nullable=True,
            false_as_none=True,
            strict_type=True,
            invalid_value=None,
            min_value=0,
            hint="Set runtime.malloc_arena_max to a non-negative integer, false, or null.",
        ),
        FieldSpec(
            "disk_reserve_mb",
            16,
            FieldKind.INT,
            nullable=True,
            false_as_none=True,
            strict_type=True,
            invalid_value=None,
            min_value=0,
            hint="Set runtime.disk_reserve_mb to a non-negative integer, false, or null.",
        ),
    )
    nofile_soft_limit: Optional[int]
    malloc_arena_max: Optional[int]
    disk_reserve_mb: Optional[int]


class SessionSection(SectionSchema):
    SECTION_PATH = ("session",)
    FIELDS = (
        FieldSpec(
            "terminal_continue",
            True,
            FieldKind.BOOL,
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
            hint="Set attachments.storage to 'hermes-home' or 'workspace'.",
        ),
    )
    storage: str


# ---- Wave 2 registered sections -----------------------------------------------------------------


class ToolOutputSection(SectionSchema):
    SECTION_PATH = ("tool_output",)
    FIELDS = (
        FieldSpec(
            "max_bytes",
            50_000,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=1,
            hint="Set tool_output.max_bytes to a positive integer.",
        ),
        FieldSpec(
            "max_lines",
            2000,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=1,
            hint="Set tool_output.max_lines to a positive integer.",
        ),
        FieldSpec(
            "max_line_length",
            2000,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=1,
            hint="Set tool_output.max_line_length to a positive integer.",
        ),
    )
    max_bytes: int
    max_lines: int
    max_line_length: int


class PrivacySection(SectionSchema):
    SECTION_PATH = ("privacy",)
    FIELDS = (
        FieldSpec(
            "redact_pii",
            False,
            FieldKind.BOOL,
            aliases=(("1", True), ("0", False)),
            hint="Set privacy.redact_pii to true or false.",
        ),
    )
    redact_pii: bool


class HumanDelaySection(SectionSchema):
    SECTION_PATH = ("human_delay",)
    FIELDS = (
        FieldSpec(
            "mode",
            "off",
            FieldKind.STR,
            choices=frozenset({"off", "natural", "custom"}),
            # Unquoted YAML 1.1 `mode: off` loads as bool False; preserve empty/0 as off too.
            aliases=((False, "off"), ("", "off"), (0, "off")),
            invalid_value="natural",
            hint="Set human_delay.mode to 'off', 'natural', or 'custom'.",
        ),
        FieldSpec(
            "min_ms",
            800,
            FieldKind.INT,
            allow_digit_separators=True,
            aliases=(("", None),),
            min_value=0,
            hint="Set human_delay.min_ms to a non-negative integer.",
        ),
        FieldSpec(
            "max_ms",
            2500,
            FieldKind.INT,
            allow_digit_separators=True,
            aliases=(("", None),),
            min_value=0,
            hint="Set human_delay.max_ms to a non-negative integer.",
        ),
    )
    mode: str
    min_ms: int
    max_ms: int


class GoalsSection(SectionSchema):
    SECTION_PATH = ("goals",)
    FIELDS = (
        FieldSpec(
            "max_turns",
            250,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=1,
            hint="Set goals.max_turns to a positive integer.",
        ),
    )
    max_turns: int


class LoopsSection(SectionSchema):
    SECTION_PATH = ("loops",)
    FIELDS = (
        FieldSpec(
            "min_interval_seconds",
            30,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=5,
            clamp_min=True,
            hint="Set loops.min_interval_seconds to an integer >= 5.",
        ),
        FieldSpec(
            "max_ticks",
            100,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=0,
            clamp_min=True,
            hint="Set loops.max_ticks to a non-negative integer (0 = unlimited).",
        ),
        FieldSpec(
            "self_paced_floor_seconds",
            60,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=10,
            clamp_min=True,
            hint="Set loops.self_paced_floor_seconds to an integer >= 10.",
        ),
        FieldSpec(
            "self_paced_ceiling_seconds",
            900,
            FieldKind.INT,
            allow_digit_separators=True,
            min_value=10,
            clamp_min=True,
            hint="Set loops.self_paced_ceiling_seconds to an integer >= 10.",
        ),
    )
    min_interval_seconds: int
    max_ticks: int
    self_paced_floor_seconds: int
    self_paced_ceiling_seconds: int


class DoctorSection(SectionSchema):
    SECTION_PATH = ("doctor",)
    FIELDS = (
        FieldSpec(
            "live_probe_timeout",
            10,
            FieldKind.FLOAT,
            min_value=1.0,
            clamp_min=True,
            hint="Set doctor.live_probe_timeout to a number >= 1.",
        ),
    )
    live_probe_timeout: float


def validate_registered_sections(config: Mapping[str, Any]) -> list[ConfigIssue]:
    """Validate every registered section present in *config* and return :class:`ConfigIssue`s."""
    issues: list[ConfigIssue] = []
    for schema_cls in _REGISTERED_SECTIONS.values():
        view = schema_cls.from_config(config)
        for problem in view.problems:
            issues.append(problem.to_config_issue())
    return issues
