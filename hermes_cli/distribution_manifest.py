"""Typed distribution declarations. No catalog lookup, setup or plugin activation here."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Annotated
from urllib.parse import parse_qsl, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import hermes_yaml as yaml
from hermes_cli import plugin_packs

Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
Text = Annotated[str, Field(pattern=r"\S")]


_CREDENTIAL = re.compile(
    r"(?i)authorization|cookie|token|secret|password|api[_-]?key|private[_-]?key|credential"
)


_VARIABLE = re.compile(r"\$\{([^}]+)\}")  # what tools/mcp/transport.py fills in when it connects


def undeclared_variables(
    servers: Iterable[McpServerRequirement], declared: Iterable[str]
) -> list[str]:
    """The ``${NAME}`` references in MCP headers and variables that ``env_requires`` leaves out."""
    values = [v for s in servers for v in (*s.headers.values(), *s.env.values())]
    names = {name for value in values for name in _VARIABLE.findall(value)}
    return sorted(names - set(declared))


def validate_catalog_env(items: list) -> None:
    """Check declarations before legacy EnvRequirement parsing can coerce flags or defaults."""
    if not isinstance(items, list):
        raise ValueError("env_requires must be a list")
    names = set()
    for item in items:
        if not isinstance(item, dict) or item.keys() - {
            "name",
            "description",
            "required",
            "default",
        }:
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


class PluginRequirement(_Declaration):
    # A distribution refers to a catalog entry, never a pack's alternate repo or inline config.
    name: Annotated[Slug, Field(max_length=64)]
    ref: str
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


class Marketplace(_Declaration):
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
    def _validate_pack(
        cls, plugins: list[PluginRequirement]
    ) -> list[PluginRequirement]:
        if not plugins:
            return plugins
        _unique([plugin.name for plugin in plugins])
        entries = [plugin.model_dump(exclude={"required"}) for plugin in plugins]
        try:
            pack = plugin_packs.parse_pack(
                yaml.safe_dump({"name": "distribution", "plugins": entries})
            )
        except plugin_packs.PackError:
            # Pack errors can include the original (invalid) value. Don't echo it to CLI/API callers.
            raise ValueError(
                "Plugins require exact 40-character commit SHAs in ref"
            ) from None
        # Pack parsing trims and case-folds refs. Retain the authored spelling and required bit,
        # but don't allow an inexact value (e.g. a trailing space) to become a different pin.
        for plugin, entry in zip(plugins, pack.plugins, strict=True):
            if plugin.ref.lower() != entry.ref:
                raise ValueError("Plugin ref must match the exact commit SHA")
        return plugins

    @model_validator(mode="after")
    def _unique_ids(self) -> DistributionDeclarations:
        _unique([item.slug for item in self.connectors])
        _unique([item.name for item in self.mcp_servers])
        return self
