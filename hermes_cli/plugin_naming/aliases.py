"""The other names a plugin package declares, and which plugin such a name means.

A manifest lists its old names under ``aliases`` (``extensions."com.nousresearch.hermes".aliases`` in a portable
``plugin.json``), a catalog entry lists the names the entry had. The ``parse_*`` functions read a declaration that
is already loaded as data: a wrong item becomes a :class:`Finding` and is left out, nothing raises.
:func:`alias_use` then decides, once for all readers of ``plugins.enabled`` / ``plugins.disabled``, what each
alias may do. Pure and standard library only: PM's isolated runtime imports this module.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

# All three are full-match patterns: ``$`` would accept a trailing newline.
IDENTIFIER_RE = re.compile(r"[a-z0-9_-]{1,64}")
OLD_NAME_RE = re.compile(r"(?!.*\.\.)[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}")
DESKTOP_ID_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9_-])?")
MAX_ALIASES = 16

_EXTENSION = "com.nousresearch.hermes"
_MANIFEST_SHAPE = "a mapping with the lists 'names' and 'desktop_ids'"
_CATALOG_SHAPE = "a list of catalog names"
_TYPE_WORDS = {bool: "boolean", int: "number", float: "number", type(None): "null", str: "text", dict: "mapping"}


@dataclass(frozen=True)
class Finding:
    """One problem with a plugin's names. *code*, *field* and *value* are compared by tools; *message* is for people."""

    code: str
    message: str
    field: str = ""  # "name", "aliases.names", ...; never a list position
    value: str = ""


@dataclass(frozen=True)
class PluginAliases:
    """Old names a manifest declares: ``names`` (manifest, folder, entry point) and ``desktop_ids``."""

    names: tuple[str, ...] = ()
    desktop_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedAliases:
    """The valid items of a declaration, and what was wrong with the others."""

    aliases: PluginAliases
    findings: tuple[Finding, ...] = ()


def _type_word(value: object) -> str:
    return _TYPE_WORDS.get(type(value), type(value).__name__)


def _shape(where: str, expected: str, got: str, field_name: str, value: str = "") -> Finding:
    return Finding("alias-shape", f"{where}: aliases must be {expected}, got {got}", field_name, value)


def _parse_items(raw: object, written: object, *, field_name: str, pattern: re.Pattern[str], own: object, where: str,
                 expected: str) -> tuple[tuple[str, ...], list[Finding]]:
    """The valid items of one alias list. *written* is the same list with every scalar as its source text."""
    if not isinstance(raw, list):
        return (), [_shape(where, expected, f"{field_name}: {_type_word(raw)}", field_name)]
    findings: list[Finding] = []
    if len(raw) > MAX_ALIASES:
        findings.append(Finding("alias-format", f"{where}: {field_name} has {len(raw)} items; only the first "
                                f"{MAX_ALIASES} count", field_name))
    texts = written if isinstance(written, list) and len(written) == len(raw) else [None] * len(raw)
    kept: list[str] = []
    for item, text in zip(raw[:MAX_ALIASES], texts):
        if isinstance(item, (Mapping, list)):
            findings.append(_shape(where, expected, f"a {_type_word(item)} inside {field_name}", field_name, str(item)))
        elif not isinstance(item, str):
            as_written = text if isinstance(text, str) else json.dumps(item, default=str).strip('"')
            findings.append(Finding(
                "not-a-string", f"{where}: {field_name} {item!r} is a {_type_word(item)}, not text. "
                f'Put it in quotes: "{as_written}"', field_name, as_written))
        elif pattern.fullmatch(item) is None:
            findings.append(Finding("alias-format", f"{where}: alias {item!r} is not a valid old name "
                                    f"(allowed: {pattern.pattern})", field_name, item))
        elif item == own:
            findings.append(Finding("alias-redundant", f"{where}: alias {item!r} repeats the plugin's own name; "
                                    "remove it", field_name, item))
        elif item in kept:
            findings.append(Finding("alias-redundant", f"{where}: alias {item!r} is listed twice in {field_name}; "
                                    "remove one", field_name, item))
        else:
            kept.append(item)
    return tuple(kept), findings


def _unusable_name(manifest: Mapping[str, Any], as_written: Mapping[str, Any], where: str) -> Finding | None:
    """Why the manifest's ``name`` cannot carry aliases: YAML reads it as something other than text, or it is blank.
    No plugin list entry can name such a plugin, so an old name must not either. Without a ``name`` the folder
    name counts, which is text."""
    name = manifest.get("name", "folder")
    if name is None or isinstance(name, str):
        name = name or ""  # `name:` and `name: ~` hold no value, so there is nothing to put in quotes
        return None if name.strip() else Finding(
            "not-a-string", f"{where}: name {name!r} is empty. Give the plugin a name", "name", name)
    text = as_written.get("name")
    text = text if isinstance(text, str) and text else json.dumps(name, default=str).strip('"')
    return Finding("not-a-string", f"{where}: name {name!r} is a {_type_word(name)}, not text. "
                   f'Put it in quotes: "{text}"', "name", text)


def _parse_mapping(raw: object, written: object, *, own: object, where: str) -> ParsedAliases:
    """The ``aliases`` mapping of a manifest whose name is *own*."""
    if not isinstance(raw, Mapping):
        return ParsedAliases(PluginAliases(), (_shape(where, _MANIFEST_SHAPE, _type_word(raw), "aliases"),))
    texts = written if isinstance(written, Mapping) else {}
    findings = [_shape(where, _MANIFEST_SHAPE, f"the key {key!r}", "aliases", str(key))
                for key in raw if key not in ("names", "desktop_ids")]
    lists: dict[str, tuple[str, ...]] = {}
    for key, pattern in (("names", OLD_NAME_RE), ("desktop_ids", DESKTOP_ID_RE)):
        if key in raw:
            lists[key], wrong = _parse_items(raw[key], texts.get(key), field_name=f"aliases.{key}", pattern=pattern,
                                             own=own, where=where, expected=_MANIFEST_SHAPE)
            findings += wrong
    return ParsedAliases(PluginAliases(**lists), tuple(findings))


def parse_native_aliases(manifest: Mapping[str, Any], *, where: str = "plugin.yaml",
                         as_written: Mapping[str, Any] | None = None) -> ParsedAliases:
    """``aliases`` of a parsed ``plugin.yaml``. *as_written* is the same file read with ``hermes_yaml.text_load``,
    so that a message can quote ``001`` where the data holds the number 1. A manifest whose own ``name`` is not
    text declares no aliases at all."""
    if "aliases" not in manifest:
        return ParsedAliases(PluginAliases())
    texts = as_written or {}
    if (wrong_name := _unusable_name(manifest, texts, where)) is not None:
        return ParsedAliases(PluginAliases(), (wrong_name,))
    return _parse_mapping(manifest["aliases"], texts.get("aliases"), own=manifest.get("name"), where=where)


def parse_portable_aliases(manifest: Mapping[str, Any], *, where: str = "plugin.json") -> ParsedAliases:
    """``extensions."com.nousresearch.hermes".aliases`` of a parsed ``plugin.json``."""
    extensions = manifest.get("extensions")
    extension = extensions.get(_EXTENSION) if isinstance(extensions, Mapping) else None
    if not isinstance(extension, Mapping) or "aliases" not in extension:
        return ParsedAliases(PluginAliases())
    if (wrong_name := _unusable_name(manifest, {}, where)) is not None:
        return ParsedAliases(PluginAliases(), (wrong_name,))
    return _parse_mapping(extension["aliases"], None, own=manifest.get("name"), where=where)


def parse_catalog_aliases(entry: Mapping[str, Any], *, where: str,
                          as_written: Mapping[str, Any] | None = None) -> tuple[tuple[str, ...], tuple[Finding, ...]]:
    """``aliases`` of a catalog entry: the names the entry had in the catalog."""
    if "aliases" not in entry:
        return (), ()
    raw = entry["aliases"]
    if not isinstance(raw, list):
        return (), (_shape(where, _CATALOG_SHAPE, _type_word(raw), "aliases"),)
    names, findings = _parse_items(raw, (as_written or {}).get("aliases"), field_name="aliases", pattern=IDENTIFIER_RE,
                                   own=entry.get("name"), where=where, expected=_CATALOG_SHAPE)
    return names, tuple(findings)


@dataclass(frozen=True)
class NamedPackage:
    """One installed plugin as the alias rule sees it."""

    key: str  # registry key, unique among the packages compared
    name: str
    accepted: frozenset[str]  # every name some reader of the plugin lists takes for it, aliases not included
    aliases: PluginAliases = PluginAliases()


@dataclass(frozen=True)
class AliasUse:
    """What a plugin's aliases may do in the plugin lists. Each reader adds the names it accepts by itself."""

    allow: frozenset[str] = frozenset()  # for plugins.enabled: aliases that can only mean this plugin
    deny: frozenset[str] = frozenset()  # for plugins.disabled: the contested ones too
    contested: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))
    """Own alias -> the keys of every package it could mean."""


NO_ALIASES = AliasUse()


def alias_use(packages: Iterable[NamedPackage]) -> dict[str, AliasUse]:
    """:class:`AliasUse` of every package that declares ``names``, by registry key.

    An alias that is another package's registry key names only that package, so it is in neither set. One that is
    another package's accepted name or alias is contested: in ``plugins.enabled`` it turns nothing on that does
    not have it by itself, in ``plugins.disabled`` it still turns its declarers off."""
    packages = list(packages)
    keys = {package.key for package in packages}
    meanings: dict[str, set[str]] = {alias: set() for package in packages for alias in package.aliases.names}
    for package in packages if meanings else ():
        for name in {*package.accepted, *package.aliases.names} & meanings.keys():
            meanings[name].add(package.key)
    uses: dict[str, AliasUse] = {}
    for package in packages:
        own = {alias for alias in package.aliases.names if alias not in keys and alias != package.name}
        contested = {alias: tuple(sorted(meanings[alias], key=str)) for alias in sorted(own) if len(meanings[alias]) > 1}
        if package.aliases.names:
            uses[package.key] = AliasUse(frozenset(own - contested.keys()), frozenset(own), MappingProxyType(contested))
    return uses


def find_by_alias(name: str, packages: Iterable[NamedPackage]) -> tuple[str, ...]:
    """Keys of the packages that declare *name* as an old name: none, one, or several when it is ambiguous."""
    packages = list(packages)
    if any(package.key == name for package in packages):
        return ()
    return tuple(sorted((package.key for package in packages if name in package.aliases.names), key=str))
