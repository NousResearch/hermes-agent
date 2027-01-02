"""Typed distribution declarations. No catalog lookup, setup or plugin activation here."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated, Any
from urllib.parse import parse_qsl, urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

# Highest agent manifest_version this Hermes reads. Absent means 1.
SUPPORTED_MANIFEST_VERSION = 1

Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
Text = Annotated[str, Field(pattern=r"\S")]


_CREDENTIAL = re.compile(
    r"(?i)authorization|cookie|token|secret|password|api[_-]?key|private[_-]?key|credential"
)


_VARIABLE = re.compile(
    r"\$\{([^}]+)\}"
)  # what tools/mcp/transport.py fills in when it connects


def undeclared_variables(
    servers: Iterable[McpServerRequirement], declared: Iterable[str]
) -> list[str]:
    """The ``${NAME}`` references in MCP headers and variables that ``env_requires`` leaves out."""
    values = [v for s in servers for v in (*s.headers.values(), *s.env.values())]
    names = {name for value in values for name in _VARIABLE.findall(value)}
    return sorted(names - set(declared))


ENV_FIELDS = frozenset({"name", "description", "required", "default"})


def manifest_version(data: dict) -> int:
    """Read before any other field: a newer format may shape the rest differently."""
    version = data.get("manifest_version", 1)
    if type(version) is not int or version < 1:
        raise ValueError("manifest_version must be a positive integer")
    return version


def newer_format(version: int) -> bool:
    return version > SUPPORTED_MANIFEST_VERSION


def field_names(names: Iterable[Any]) -> str:
    """Field names fit for a log or a report. Whoever wrote the file chose them."""
    shown = sorted(re.sub(r"[^A-Za-z0-9_.-]", "?", str(name)[:64]) for name in names)
    more = f" and {len(shown) - 5} more" if len(shown) > 5 else ""
    return ", ".join(shown[:5]) + more


@lru_cache(maxsize=256)
def _note(where: str, names: str) -> None:
    # Once: manifests and listings are read often.
    logger.info("Unknown agent field in %s: %s", where, names)


_MAX_KEPT_DEPTH = 32


def _plain(value: Any, depth: int = _MAX_KEPT_DEPTH) -> bool:
    """Whether a kept value survives YAML and the receipt's JSON digest unchanged. Writing one that
    is nested too deeply would exhaust the stack."""
    if isinstance(value, (dict, list)) and not depth:
        return False
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and _plain(v, depth - 1) for k, v in value.items()
        )
    if isinstance(value, list):
        return all(_plain(v, depth - 1) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int, bool))


def _same(value: Any) -> str:
    # Python takes True for 1; a reviewed entry has to match exactly.
    return json.dumps(value, sort_keys=True)


class UnknownField(ValueError):
    """A strict read met a field this Hermes does not know, and names it."""


@dataclass
class UnknownFields:
    """Sorts the fields this Hermes does not know. ``strict`` is for authors and refuses them all.

    Otherwise they are set aside so the known fields are judged first, and :meth:`settle` refuses
    afterwards when only a newer Hermes could read the rest.
    """

    strict: bool = False
    newer: bool = False
    kept: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)
    unsupported: set[int] = field(default_factory=set)

    def split(self, row: Any, known: Collection[str], where: str) -> tuple[Any, dict]:
        if not isinstance(row, dict):
            return row, {}
        extra = {key: value for key, value in row.items() if key not in known}
        if not extra:
            return row, {}
        if self.strict:
            raise UnknownField(f"Unknown field in {where}: {field_names(extra)}")
        _note(where, field_names(extra))
        return {key: value for key, value in row.items() if key in known}, extra

    def refuse(self, rows: Any, known: Collection[str], where: str) -> Any:
        """For groups that decide what is installed, run or sent."""
        if not isinstance(rows, list):
            return rows
        result = []
        for row in rows:
            rest, extra = self.split(row, known, where)
            self.newer = self.newer or bool(extra)
            result.append(rest)
        return result

    def keep(self, row: Any, known: Collection[str], where: str, at: int = 0) -> Any:
        rest, extra = self.split(row, known, where)
        if extra:
            if not _plain(extra):
                raise ValueError(f"Invalid value in {where}: {field_names(extra)}")
            self.kept[where, at] = extra
        return rest

    def plugins(self, rows: Any, known: Collection[str]) -> Any:
        if self.strict or not isinstance(rows, list):
            return self.refuse(rows, known, "plugins")
        result = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                self.newer = True
                continue
            rest = self.keep(row, known, "plugins", index)
            if ("plugins", index) in self.kept:
                if row.get("required") is False:
                    self.unsupported.add(index)
                else:
                    self.newer = True
            result.append(rest)
        return result

    def mark(self, plugins: list) -> list:
        for index, plugin in enumerate(plugins):
            plugin._extra = self.kept.get(("plugins", index), {})
            plugin._unsupported = index in self.unsupported
        return plugins

    def settle(self) -> None:
        if self.newer:
            raise needs_newer_hermes()


def needs_newer_hermes() -> Exception:
    # Defined beside the errors current callers catch.
    from hermes_cli.profile_distribution import NewerHermesRequired

    return NewerHermesRequired()


class KeepsExtra(BaseModel):
    """Fields set aside by :class:`UnknownFields`. Never dumped, so never shown or acted on."""

    _extra: dict[str, Any] = PrivateAttr(default_factory=dict)
    _unsupported: bool = PrivateAttr(default=False)

    @property
    def extra(self) -> dict[str, Any]:
        return self._extra

    @property
    def unsupported(self) -> bool:
        """An optional plugin whose entry this Hermes cannot fully read."""
        return self._unsupported


def reviewed_plugin(plugin: Any) -> dict[str, Any]:
    """What a package and its listing must agree on, unknown fields included."""
    data = plugin.model_dump(include={"name", "ref", "required"})
    return {**data, "extra": _same(plugin.extra)} if plugin.extra else data


def validate_catalog_env(items: list) -> None:
    """Check declarations before legacy EnvRequirement parsing can coerce flags or defaults."""
    if not isinstance(items, list):
        raise ValueError("env_requires must be a list")
    names = set()
    for item in items:
        if not isinstance(item, dict) or item.keys() - ENV_FIELDS:
            raise ValueError("Invalid env_requires declaration")
        name = item.get("name")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", name)
            or name in names
        ):
            raise ValueError(
                "env_requires names must be unique environment variable names"
            )
        names.add(name)
        if not isinstance(item.get("required", True), bool) or not isinstance(
            item.get("description", ""), str
        ):
            raise ValueError(
                "env_requires expects boolean required and text description"
            )
        if item.get("default") is not None and (
            not isinstance(item["default"], str) or _CREDENTIAL.search(name)
        ):
            raise ValueError("env_requires defaults must be non-secret text")


class _Declaration(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", hide_input_in_errors=True
    )


class PluginRequirement(_Declaration, KeepsExtra):
    # A distribution refers to a catalog entry, never a pack's alternate repo or inline config.
    name: Annotated[Slug, Field(max_length=64)]
    # Kept as written in older packages, but never installed: the plugin catalog decides the commit.
    ref: str = Field(
        default="", pattern=r"^[0-9a-fA-F]{40}$", exclude_if=lambda ref: not ref
    )
    required: bool = True


class ConnectorRequirement(_Declaration):
    slug: Slug
    name: str = ""
    description: str = ""
    required: bool = False


class McpServerRequirement(_Declaration):
    name: Slug
    description: str = ""
    required: bool = False
    url: str = ""
    command: str = ""
    args: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    auth: str = ""

    @field_validator("headers", "env")
    @classmethod
    def _no_credentials(cls, values: dict[str, str]) -> dict[str, str]:
        for key, value in values.items():
            if _CREDENTIAL.search(key):
                if not re.fullmatch(r"(?:Bearer )?\$\{[A-Z][A-Z0-9_]*\}", value):
                    raise ValueError(
                        "Reference an environment variable instead of embedding credentials"
                    )
        return values

    @model_validator(mode="after")
    def _transport(self) -> McpServerRequirement:
        if self.url:
            try:
                parts = urlsplit(self.url)
                _ = parts.port  # also reject out-of-range/malformed ports
            except ValueError:
                raise ValueError("Invalid MCP URL") from None
            if "${" in self.url:
                raise ValueError("Do not use ${NAME} in MCP URLs; send it in a header")
            if any(_CREDENTIAL.search(key) for key, _ in parse_qsl(parts.query)):
                raise ValueError("Do not embed credentials in MCP URLs")
            if (
                self.command
                or not re.fullmatch(r"https?://[^\s\\]+", self.url)
                or not parts.hostname
                or parts.username is not None
                or (
                    parts.scheme == "http"
                    and parts.hostname not in {"localhost", "127.0.0.1"}
                )
            ):
                raise ValueError(
                    "Use one MCP transport: HTTPS, local HTTP or a command"
                )
        return self


class Starter(_Declaration):
    label: Text
    prompt: Text


class Playbook(_Declaration):
    name: Slug
    title: str = ""
    description: str = ""


class Routine(_Declaration):
    id: Slug
    description: Text


def _unique(keys: list[str]) -> None:
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate declaration")


class Marketplace(_Declaration, KeepsExtra):
    title: str = ""
    category: str = ""
    tags: list[Text] = Field(default_factory=list)
    toolsets: list[Text] = Field(default_factory=list)
    job: str = ""
    not_my_job: str = ""
    instructions: str = ""
    starters: list[Starter] = Field(default_factory=list)
    playbooks: list[Playbook] = Field(default_factory=list)
    routines: list[Routine] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> Marketplace:
        _unique([playbook.name for playbook in self.playbooks])
        _unique([routine.id for routine in self.routines])
        return self


class DistributionDeclarations(_Declaration):
    plugins: list[PluginRequirement] = Field(default_factory=list)
    connectors: list[ConnectorRequirement] = Field(default_factory=list)
    mcp_servers: list[McpServerRequirement] = Field(default_factory=list)
    marketplace: Marketplace | None = None

    @field_validator("plugins")
    @classmethod
    def _unique_plugins(
        cls, plugins: list[PluginRequirement]
    ) -> list[PluginRequirement]:
        _unique([plugin.name for plugin in plugins])
        return plugins

    @model_validator(mode="after")
    def _unique_ids(self) -> DistributionDeclarations:
        _unique([item.slug for item in self.connectors])
        _unique([item.name for item in self.mcp_servers])
        return self


def _installed_plugins(rows: Any, newer: bool) -> list[PluginRequirement]:
    if not isinstance(rows, list):
        raise ValueError("plugins must be a list")
    if not all(isinstance(row, dict) for row in rows):
        raise needs_newer_hermes()
    found, known = UnknownFields(), PluginRequirement.model_fields
    split = [found.split(row, known, "plugins") for row in rows]
    plugins = DistributionDeclarations.model_validate(
        {"plugins": [rest for rest, _ in split]}
    ).plugins
    for plugin, (_, extra) in zip(plugins, split):
        # Required or not: nothing acts on an entry that is not fully read.
        plugin._extra, plugin._unsupported = extra, newer or bool(extra)
    return plugins


def _reads(key: str, value: Any) -> bool:
    try:
        Marketplace.model_validate({key: value})
    except ValueError:
        return False
    return True


def _installed_marketplace(market: Any, newer: bool) -> Marketplace:
    if not isinstance(market, dict):
        raise ValueError("marketplace must be a mapping")
    found = UnknownFields()
    known = Marketplace.model_fields.keys() | _MISPLACED
    market, extra = found.split(market, known, "marketplace")
    market = dict(market)
    if "routines" in market:
        # Only what they are called and do. The routines themselves are in the cron store.
        market["routines"] = found.refuse(
            market["routines"], Routine.model_fields, "routines"
        )
    if newer:
        market = {key: value for key, value in market.items() if _reads(key, value)}
    parsed = Marketplace.model_validate(market)
    parsed._extra = extra
    return parsed


def _installed_rows(key: str, rows: Any, model: type[BaseModel]) -> Any:
    found = UnknownFields()
    rows = found.refuse(rows, model.model_fields, key)
    parsed = DistributionDeclarations.model_validate({key: rows})
    found.settle()
    return getattr(parsed, key)


def installed_declarations(
    raw: dict, *, newer: bool, lenient: bool
) -> dict[str, Any]:
    """What this Hermes can read of a copy that is already on disk, for display and comparison.

    A group only a newer Hermes reads is left out. ``newer`` says the whole manifest is in a newer
    format, so no plugin in it is supported. ``lenient`` also leaves out a malformed group.
    """
    from hermes_cli.profile_distribution import NewerHermesRequired

    read = {
        "plugins": lambda rows: _installed_plugins(rows, newer),
        "marketplace": lambda market: _installed_marketplace(market, newer),
        "connectors": lambda rows: _installed_rows(
            "connectors", rows, ConnectorRequirement
        ),
        "mcp_servers": lambda rows: _installed_rows(
            "mcp_servers", rows, McpServerRequirement
        ),
    }
    groups = {}
    for key, value in raw.items():
        try:
            groups[key] = read[key](value)
        except NewerHermesRequired:
            continue
        except ValueError:
            if not lenient:
                raise
    return groups


# Setup belongs at the top level. Ignored here, it would silently go missing.
_MISPLACED = frozenset(
    {
        *("plugins", "connectors", "mcp_servers", "env_requires"),
        *("pack", "plugin_pack", "plugin_packs"),
        *("manifest_version", "hermes_requires"),
    }
)


def parse_declarations(
    data: dict, raw: dict, *, strict: bool = False
) -> DistributionDeclarations:
    """The one parser for a catalog package. ``strict`` refuses and names every unknown field."""
    found = UnknownFields(strict)
    env = data.get("env_requires", [])
    validate_catalog_env(found.refuse(env, ENV_FIELDS, "env_requires"))
    if "marketplace" in raw and not isinstance(raw["marketplace"], dict):
        raise ValueError("marketplace must be a mapping")
    raw = dict(raw)
    if "plugins" in raw:
        raw["plugins"] = found.plugins(raw["plugins"], PluginRequirement.model_fields)
    for group, model in (
        ("connectors", ConnectorRequirement),
        ("mcp_servers", McpServerRequirement),
    ):
        if group in raw:
            raw[group] = found.refuse(raw[group], model.model_fields, group)
    market = raw.get("marketplace")
    if isinstance(market, dict):
        # Misplaced setup stays in, for the model to refuse as before.
        known = Marketplace.model_fields.keys() | (
            frozenset() if strict else _MISPLACED
        )
        market = dict(found.keep(market, known, "marketplace"))
        if "routines" in market:
            market["routines"] = found.refuse(
                market["routines"], Routine.model_fields, "routines"
            )
        if strict:
            for group, model in (("starters", Starter), ("playbooks", Playbook)):
                found.refuse(market.get(group), model.model_fields, group)
        raw["marketplace"] = market
    parsed = DistributionDeclarations.model_validate(raw)
    found.settle()
    found.mark(parsed.plugins)
    if parsed.marketplace is not None:
        parsed.marketplace._extra = found.kept.get(("marketplace", 0), {})
    return parsed
