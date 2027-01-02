"""Profile distributions — shareable, packaged Hermes profiles via git.

Sources: a git URL (``github.com/user/repo``, ``https://...``, ``git@...``, ``ssh://``,
``git://``) or a local directory that already contains ``distribution.yaml`` (profile
development before the first push).
"""

from __future__ import annotations

import contextlib
import operator
import os
import re
import shutil
import stat
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence
from urllib.parse import urlsplit

import hermes_yaml as yaml

from agent.redact import redact_log_urls
from agent.skill_utils import DIST_SWAP_DIR
from hermes_cli._subprocess_compat import noninteractive_git_env
from hermes_cli.archive_safe import normalize_archive_parts
from hermes_cli.boot_bootstrap import read_git_head
from hermes_cli.profiles import (
    DEFAULT_EXPORT_EXCLUDE_ROOT, profile_path_contains_private_store,
    profile_path_is_private,
)
from hermes_cli.profiles_initialization import InvalidConsentConfig, is_consent_store, read_consent_config, reset_shared_consent
from hermes_constants import clear_named_profile_deleted
from utils import rmtree_readonly

if TYPE_CHECKING:
    from hermes_cli.distribution_manifest import (
        ConnectorRequirement, Marketplace, McpServerRequirement, PluginRequirement,
    )

MANIFEST_FILENAME = "distribution.yaml"
ENV_TEMPLATE_FILENAME = ".env.template"
ENV_EXAMPLE_FILENAME = ".env.EXAMPLE"
# What reading a hand-written YAML file raises: bad scalar tags surface as ValueError or LookupError.
YAML_READ_ERRORS = (OSError, ValueError, LookupError, RecursionError, yaml.YAMLError)

# Default distribution-owned paths (relative to profile root). Authors may override via
# ``distribution_owned:``. config.yaml is dist-owned but preserved on update by default.
DEFAULT_DIST_OWNED: tuple[str, ...] = ("SOUL.md", "config.yaml", "mcp.json", "skills", "cron", MANIFEST_FILENAME)

# Distribution-specific user data extends the shared profile/runtime exclusions.
USER_OWNED_EXCLUDE: frozenset = DEFAULT_EXPORT_EXCLUDE_ROOT | frozenset({
    "memories", "sessions", "plans", "workspace", "home", "backups", "cache", "local",
})

# Profile distributions own cron definitions, not scheduler state. The runtime has
# one canonical multi-record store; every sibling under cron/ is runtime data.
_CRON_STORE_REL = ("cron", "jobs.json")


# What Agents Marketplace keeps in a profile it installed, or in a clone of one. A folder holding the receipt
# is taken for an installed agent, and the origin record decides which recalls reach a clone's skills, so a
# package from outside the catalog never writes these, at any depth.
_MARKET_FILES = frozenset({
    ".market-ownership.json", ".market-origin.json", ".market-update.json", ".market-update.lock"})


def _opened_name(part: str) -> str:
    """The name a case-insensitive filesystem or Windows (trailing dots and spaces, streams) opens for *part*."""
    return part.partition(":")[0].rstrip(" .").casefold()


def _market_files(_directory: str, names: Sequence[str]) -> set[str]:
    """The Marketplace files among *names*, as a ``shutil.copytree`` ignore function."""
    return {name for name in names if _opened_name(name) in _MARKET_FILES}


def _is_installer_owned_path(parts: tuple[str, ...]) -> bool:
    """Entries a distribution never writes: credential stores (and Hermes' copies of them) at any
    depth, the recipient's shell-hook approvals, and runtime-owned entries nested under otherwise
    distribution-owned roots."""
    # Replacing a held lock lets a second writer acquire a different inode.
    if parts[0].rstrip(" .").casefold() == "config.yaml.lock":
        return True
    if profile_path_is_private(parts) or is_consent_store(parts[0]):
        return True
    if len(parts) < 2:
        return False
    if parts[0] == "cron":
        return parts[:2] != _CRON_STORE_REL
    # Root-level dot entries under skills are Hermes bookkeeping (.hub,
    # .usage.json, curator state, bundled manifest, locks, archives, ...).
    return parts[0] == "skills" and len(parts) == 2 and parts[1].startswith(".")



class DistributionError(Exception):
    """Raised for distribution install/update failures."""


class DistributionManifestError(DistributionError):
    """Malformed distribution metadata."""


class NewerHermesRequired(DistributionManifestError, ValueError):
    """Written for a later Hermes. Also a ValueError, which catalog callers catch. The text is fixed."""

    def __init__(self, *_: object) -> None:
        super().__init__("This agent needs a newer version of Hermes. Update Hermes first.")


class PluginReviewRequired(DistributionError):
    """Required dependencies cannot be silently dropped by generic profile installs."""


class MarketplaceUpdateRequired(DistributionError):
    """A catalog-managed profile needs reviewed updates, not a generic re-pull."""


# Manifest

_DECLARATIONS = ("plugins", "connectors", "mcp_servers", "marketplace")


def _written_as_agent(data: dict) -> bool:
    """Outside the catalog the setup groups may hold an author's own notes. An agent has a title and
    toolsets under ``marketplace``. A newer format may not, but its number says what it is."""
    market = data.get("marketplace")
    if not isinstance(market, dict):
        return False
    from hermes_cli.distribution_manifest import newer_format

    version, title, toolsets = data.get("manifest_version"), market.get("title"), market.get("toolsets")
    return (type(version) is int and newer_format(version)
            or bool(title and toolsets) and isinstance(title, str) and isinstance(toolsets, list))


def _refuse_unread_setup(data: dict) -> None:
    """A direct install would drop setup it cannot read and still report success. Asked only before
    copying a package: a copy that is already installed stays readable."""
    from hermes_cli.distribution_manifest import (
        ENV_FIELDS, ConnectorRequirement, McpServerRequirement, UnknownFields,
    )
    from tools.toolsets import CONFIGURABLE_TOOLSETS, TOOLSETS, UNLISTED_TOOLSETS

    found = UnknownFields()
    found.refuse(data.get("connectors"), ConnectorRequirement.model_fields, "connectors")
    found.refuse(data.get("mcp_servers"), McpServerRequirement.model_fields, "mcp_servers")
    found.refuse(data.get("env_requires"), ENV_FIELDS, "env_requires")
    # Outside the catalog a package may also name a toolset that no listed agent may have.
    known = {name for name, *_ in CONFIGURABLE_TOOLSETS} | TOOLSETS.keys() | UNLISTED_TOOLSETS
    if any(isinstance(name, str) and name not in known for name in data["marketplace"]["toolsets"]):
        found.newer = True
    found.settle()


def _format_version(data: dict, *, catalog: bool, installing: bool, installed: bool = False) -> int:
    """Refuse what only a newer Hermes reads, before any other field is parsed. An ``installed`` copy only
    reports its number."""
    if "manifest_version" not in data and not installing:
        return 1
    if not catalog and not _written_as_agent(data):
        return 1  # An author's own number
    from hermes_cli.distribution_manifest import manifest_version, newer_format

    try:
        version = manifest_version(data)
    except ValueError as exc:
        if installed:
            return 1
        raise DistributionManifestError(str(exc)) from None
    if installed:
        return version
    if newer_format(version):
        raise NewerHermesRequired()
    spec = data.get("hermes_requires")
    if installing and spec and not isinstance(spec, _CONTAINERS):
        from hermes_cli.version_info import get_version_info
        try:
            current = _parse_semver(get_version_info().base_version)
            clauses = parse_hermes_requires(str(spec))
        except DistributionError:
            return version  # check_hermes_requires reports it later
        # Only a floor this Hermes is below. An upper limit keeps its own message.
        if any(op in (">=", "==", ">") and current <= wanted and not _VERSION_OPS[op](current, wanted)
               for op, _, wanted in clauses):
            raise NewerHermesRequired()
    return version


def _installed_fields(data: dict, *, catalog: bool, newer: bool) -> dict:
    """A copy on disk without the values outside the declaration groups that only a newer Hermes reads."""
    from hermes_cli.distribution_manifest import ENV_FIELDS, validate_catalog_env

    data, env = dict(data), data.get("env_requires")
    if isinstance(env, list) and (catalog or newer):
        env = [{k: v for k, v in row.items() if k in ENV_FIELDS} if isinstance(row, dict) else row for row in env]
        data["env_requires"] = env
    if newer:
        for key in ("description", "hermes_requires", "author", "license"):
            if isinstance(data.get(key), _CONTAINERS):
                del data[key]
        owned = data.get("distribution_owned")
        if owned and not (isinstance(owned, list) and all(isinstance(path, str) for path in owned)):
            del data["distribution_owned"]  # Unknown owner: without a list the package owns every file.
        if not isinstance(env, list) or not all(isinstance(r, dict) and isinstance(r.get("name"), str) for r in env):
            data.pop("env_requires", None)
    if catalog:
        try:
            validate_catalog_env(data.get("env_requires", []))
        except ValueError as exc:
            if not newer:
                raise DistributionManifestError(str(exc)) from None
            del data["env_requires"]
    return data


def _declarations(data: dict, *, catalog: bool, strict: bool = False, installed: bool = False,
                  newer: bool = False) -> dict[str, Any]:
    raw = {key: data[key] for key in _DECLARATIONS if key in data}
    if not catalog and not any(raw.values()):
        return {}  # Ordinary profile reads (including SOUL.md ownership) need no catalog models.
    from pydantic import ValidationError
    from hermes_cli.distribution_manifest import (
        DistributionDeclarations, field_names, installed_declarations, parse_declarations,
    )

    if installed and not catalog and _written_as_agent(data):
        return installed_declarations(raw, newer=newer, lenient=True)
    if not catalog:
        # Outside the catalog these keys were always free for an author's own notes. A group that is
        # not a declaration is dropped whole, so nothing it names is installed or listed.
        groups, agent = {}, _written_as_agent(data)
        for key, value in raw.items():
            try:
                if agent and key in ("plugins", "marketplace"):
                    # An addition from a later Hermes must not lose the plugins an agent requires.
                    groups[key] = getattr(parse_declarations({}, {key: value}), key)
                else:
                    groups[key] = getattr(DistributionDeclarations.model_validate({key: value}), key)
            except NewerHermesRequired:
                raise
            except ValidationError:
                continue
            except ValueError as exc:  # an unknown field whose value cannot be kept
                if key == "plugins":
                    raise DistributionManifestError(str(exc)) from None
        # Bare names are an author's notes, unless the package is written as an agent.
        if not agent and not groups.get("marketplace") and not all(p.ref for p in groups.get("plugins", ())):
            del groups["plugins"]
        return groups

    if data.keys() & {"pack", "plugin_pack", "plugin_packs"} and not newer:
        raise DistributionManifestError("Declare plugins only in the top-level plugins list")
    if strict and (unknown := data.keys() - {
            name for name in DistributionManifest.__dataclass_fields__ if not name.startswith("_")}):
        raise DistributionManifestError(f"Unknown field in {MANIFEST_FILENAME}: {field_names(unknown)}")
    try:
        if installed:
            return installed_declarations(raw, newer=newer, lenient=newer)
        return dict(parse_declarations(data, raw, strict=strict))
    except NewerHermesRequired:
        raise
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False)[0]
        field = error["loc"][0] if error["loc"] else "declarations"
        raise DistributionManifestError(f"Invalid distribution {field}: {error['msg']}") from None
    except ValueError as exc:
        raise DistributionManifestError(str(exc)) from exc


def _validate_origin(catalog_id: str, source: str, revision: str, subdir: str) -> None:
    if not all(isinstance(item, str) for item in (catalog_id, source, revision, subdir)):
        raise DistributionManifestError("Catalog provenance must contain strings")
    if not re.fullmatch(r"[a-z0-9_-]{1,64}", catalog_id):
        raise DistributionManifestError("Invalid distribution catalog_id")
    if subdir and (not re.fullmatch(r"[A-Za-z0-9._/-]+", subdir)
                   or any(part in ("", ".", "..") for part in subdir.split("/"))):
        raise DistributionManifestError("Invalid distribution subdir")
    if source == f"bundled:{catalog_id}":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]*", revision):
            raise DistributionManifestError("Bundled distributions require a version or revision")
        return
    if not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise DistributionManifestError("A catalog repository requires an exact commit SHA")
    try:
        parts = urlsplit(source)
        _ = parts.port
    except ValueError:
        raise DistributionManifestError("Invalid catalog source URL") from None
    if (not re.fullmatch(r"https://[^\s\\?#]+", source) or not parts.hostname
            or parts.username is not None or not parts.path.strip("/")):
        raise DistributionManifestError("Catalog source must be a credential-free HTTPS repository URL")


# Every value and character, counted again each time a YAML alias repeats it.
_MAX_MANIFEST_SIZE = 1_000_000
_CONTAINERS = (dict, list, tuple, set)


def _check_size(data: Any) -> None:
    """A few hundred bytes of nested aliases can stand for gigabytes once printed or written out.
    Counting stops at the limit, so this check never costs more than reading a large manifest."""
    left, pending = _MAX_MANIFEST_SIZE, [data]
    while pending:
        item = pending.pop()
        left -= 1 + (len(item) if isinstance(item, str) else 0)
        if left < 0:
            raise DistributionManifestError(f"{MANIFEST_FILENAME} is too large")
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, _CONTAINERS):
            pending.extend(item)


_TEXT_FIELDS = ("name", "version", "description", "hermes_requires", "author", "license", "source", "installed_at")


def _check_text(data: dict) -> None:
    """A catalog manifest may not put a list or a mapping where text belongs. Others are read as text."""
    values = [(key, data.get(key) or "") for key in _TEXT_FIELDS]
    for entry in data.get("env_requires") or ():
        if isinstance(entry, dict):
            values += [(key, entry.get(key) or "") for key in ("name", "description")]
            values.append(("env_requires default", entry.get("default")))
    values += [("distribution_owned entry", entry) for entry in data.get("distribution_owned") or ()]
    for label, value in values:
        if isinstance(value, _CONTAINERS):
            raise DistributionManifestError(f"{label} must be text, not a list or a mapping")


def _str(data: dict, key: str, default: str = "") -> str:
    return str(data.get(key) or default)


@dataclass
class EnvRequirement:
    name: str
    description: str = ""
    required: bool = True
    default: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Any) -> EnvRequirement:
        if not isinstance(data, dict):
            raise DistributionManifestError(f"env_requires entry must be a mapping, got {type(data).__name__}")
        name = _str(data, "name").strip()
        if not name:
            raise DistributionManifestError("env_requires entry missing 'name'")
        return cls(
            name=name, description=_str(data, "description"), required=bool(data.get("required", True)),
            default=data.get("default"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "description": self.description}
        if not self.required:
            out["required"] = False
        if self.default is not None:
            out["default"] = self.default
        return out


@dataclass
class DistributionManifest:
    name: str
    version: str = "0.1.0"
    description: str = ""
    hermes_requires: str = ""
    author: str = ""
    license: str = ""
    env_requires: list[EnvRequirement] = field(default_factory=list)
    distribution_owned: list[str] = field(default_factory=list)
    # Tracked after install — where we pulled from, so ``update`` can re-pull.
    source: str = ""
    # ISO-8601 UTC timestamp written on install/update (empty in repo-shipped manifests).
    installed_at: str = ""
    plugins: list[PluginRequirement] = field(default_factory=list)
    connectors: list[ConnectorRequirement] = field(default_factory=list)
    mcp_servers: list[McpServerRequirement] = field(default_factory=list)
    marketplace: Marketplace | None = None
    # Installer-owned. The catalog id stays stable even when the local profile name changes.
    catalog_id: str = ""
    revision: str = ""
    subdir: str = ""
    manifest_version: int = field(default=1, kw_only=True)
    # Keep an explicit [] distinct from an omitted group without adding fields to old files.
    _declared: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False, kw_only=True)
    # An installed copy is read in part: never written back. ``_unread`` names the groups left out.
    _installed: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _unread: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False, kw_only=True)

    @classmethod
    def from_dict(cls, data: Any, *, catalog: bool = False, strict: bool = False,
                  installing: bool = False, installed: bool = False) -> DistributionManifest:
        """``strict`` refuses unknown fields, for authors. ``installing`` also checks ``hermes_requires`` first.
        ``installed`` is for a copy already on disk, never for a package: a newer Hermes may have written it, so
        what this one cannot read is left out. Identity, ownership and provenance are still checked."""
        if not isinstance(data, dict):
            raise DistributionManifestError(f"{MANIFEST_FILENAME} must be a mapping, got {type(data).__name__}")
        _check_size(data)
        version = _format_version(data, catalog=catalog or "catalog_id" in data, installing=installing,
                                  installed=installed)
        name = _str(data, "name").strip()
        if not name:
            raise DistributionManifestError(f"{MANIFEST_FILENAME} missing 'name'")
        # Without a catalog id, ``revision`` and ``subdir`` are an author's own notes, not our provenance.
        catalog = catalog or "catalog_id" in data
        if catalog and any(key in data for key in ("catalog_id", "revision", "subdir")):
            _validate_origin(data.get("catalog_id", ""), data.get("source", ""),
                             data.get("revision", ""), data.get("subdir", ""))
        newer = False
        if installed:
            from hermes_cli.distribution_manifest import newer_format
            newer = newer_format(version)
            data = _installed_fields(data, catalog=catalog, newer=newer)
        env_raw = data.get("env_requires") or []
        if not isinstance(env_raw, list):
            raise DistributionManifestError("env_requires must be a list")
        dist_owned_raw = data.get("distribution_owned") or []
        if dist_owned_raw and not isinstance(dist_owned_raw, list):
            raise DistributionManifestError("distribution_owned must be a list")
        if catalog:
            _check_text(data)
        groups = _declarations(data, catalog=catalog, strict=strict, installed=installed, newer=newer)
        return cls(
            name=name, version=_str(data, "version", "0.1.0"), description=_str(data, "description"),
            hermes_requires=_str(data, "hermes_requires"), author=_str(data, "author"),
            license=_str(data, "license"), env_requires=[EnvRequirement.from_dict(e) for e in env_raw],
            distribution_owned=[str(p).strip().strip("/") for p in dist_owned_raw if str(p).strip()],
            source=_str(data, "source"), installed_at=_str(data, "installed_at"),
            catalog_id=_str(data, "catalog_id"), revision=_str(data, "revision") if catalog else "",
            subdir=_str(data, "subdir") if catalog else "",
            manifest_version=version, _declared=frozenset(groups.keys() & data.keys()), _installed=installed,
            _unread=frozenset(key for key in _DECLARATIONS if installed and data.get(key) and key not in groups),
            **groups,
        )

    @property
    def unread_plugins(self) -> bool:
        return "plugins" in self._unread

    def lists_plugins(self, names: Sequence[str]) -> bool:
        """Whether these are the receipt's plugin names. A list that only a newer Hermes reads names none
        here, and the receipt already covers its bytes."""
        return self.unread_plugins or tuple(sorted(p.name for p in self.plugins)) == tuple(names)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "version": self.version}
        if self.manifest_version != 1:
            out["manifest_version"] = self.manifest_version
        # Key order is the on-disk YAML order (write_manifest uses sort_keys=False).
        optional = (
            ("description", self.description), ("hermes_requires", self.hermes_requires),
            ("author", self.author), ("license", self.license),
            ("env_requires", [e.to_dict() for e in self.env_requires]),
            # Unknown fields stay on disk for the Hermes that understands them.
            ("plugins", [{**p.model_dump(), **p.extra} for p in self.plugins]),
            ("connectors", [c.model_dump(exclude_unset=True) for c in self.connectors]),
            ("mcp_servers", [m.model_dump(exclude_unset=True) for m in self.mcp_servers]),
            ("distribution_owned", self.distribution_owned), ("source", self.source),
            ("installed_at", self.installed_at), ("catalog_id", self.catalog_id),
            ("revision", self.revision), ("subdir", self.subdir),
        )
        out.update((k, v) for k, v in optional if v or k in self._declared)
        if self.marketplace is not None:
            out["marketplace"] = {**self.marketplace.model_dump(exclude_unset=True), **self.marketplace.extra}
        return out


def _manifest_data(profile_dir: Path) -> Any:
    """What the manifest file holds, or None if it is absent."""
    mf_path = profile_dir / MANIFEST_FILENAME
    if not mf_path.is_file():
        return None
    try:
        return yaml.safe_load(mf_path.read_text(encoding="utf-8-sig")) or {}
    except YAML_READ_ERRORS as exc:
        # Parser diagnostics can include the offending YAML line, including credential values.
        raise DistributionManifestError(f"Failed to parse {mf_path}: {type(exc).__name__}") from None


def read_manifest(profile_dir: Path, *, catalog: bool = False, strict: bool = False,
                  installing: bool = False, installed: bool = False) -> Optional[DistributionManifest]:
    """Return the manifest, or None if absent. Use ``catalog=True`` for a reviewed
    source to enforce setup declaration rules even without a marketplace section, and
    ``installed=True`` for a profile's own copy, which a newer Hermes may have written."""
    data = _manifest_data(profile_dir)
    if data is None:
        return None
    return DistributionManifest.from_dict(data, catalog=catalog, strict=strict, installing=installing,
                                          installed=installed)


def write_manifest(profile_dir: Path, manifest: DistributionManifest) -> Path:
    """Atomically write ``distribution.yaml``. A bare write_text() truncates before the dump
    lands and read_manifest() treats a missing/unparseable manifest as "not a distribution",
    so an interrupted install/update would silently demote the profile."""
    if manifest._installed:
        raise DistributionError("An installed manifest is read in part and cannot be written back")
    mf_path = profile_dir / MANIFEST_FILENAME
    from utils import atomic_yaml_write

    # create_mode=0o644: with an explicit `distribution_owned` allowlist that omits
    # distribution.yaml, _copy_dist_payload reaches here with no manifest on disk. It is a
    # shareable descriptor, not a secret — don't leave it at mkstemp's 0600. An existing
    # file's mode is preserved.
    atomic_yaml_write(mf_path, manifest.to_dict(), sort_keys=False, default_flow_style=False, create_mode=0o644)
    return mf_path


# Version check

_VERSION_OP_RE = re.compile(r"^\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$")
_VERSION_OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne, ">": operator.gt, "<": operator.lt}


def _parse_semver(v: str) -> tuple[int, int, int]:
    """major.minor.patch only; pre-release / build metadata ("0.12.0-rc1+abc") stripped."""
    parts = re.split(r"[-+]", str(v).strip().lstrip("v"), maxsplit=1)[0].split(".")
    parts += ["0"] * (3 - len(parts))
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError as exc:
        raise DistributionError(f"Unparseable version: {v!r}") from exc


def parse_hermes_requires(spec: str) -> list[tuple[str, str, tuple[int, int, int]]]:
    """``(operator, version as written, parsed version)`` per comma-separated clause (bare version = ``>=``).
    An unreadable or empty clause raises DistributionError; a blank spec has no clauses."""
    if not spec or not spec.strip():
        return []
    clauses = []
    for clause in spec.split(","):
        m = _VERSION_OP_RE.match(clause)
        op, target = m.groups() if m else (">=", clause.strip())
        clauses.append((op, target, _parse_semver(target)))
    return clauses


def check_hermes_requires(spec: str, current_version: str) -> None:
    """Raise DistributionError unless ``current_version`` satisfies every clause of ``spec``."""
    if not spec or not spec.strip():
        return
    current = _parse_semver(current_version)
    clauses = parse_hermes_requires(spec)
    if not all(_VERSION_OPS[op](current, wanted) for op, _, wanted in clauses):
        required = ",".join(op + target for op, target, _ in clauses)
        raise DistributionError(f"This distribution requires Hermes {required}, but you have {current_version}.")


def _env_template_from_manifest(manifest: DistributionManifest) -> str:
    """Generate a ``.env.template`` body from env_requires."""
    lines = [
        "# Environment variables required by this Hermes distribution.",
        "# Copy to `.env` and fill in your own values before running.", "",
    ]
    for req in manifest.env_requires:
        if req.description:
            lines.append(f"# {req.description}")
        default_val = req.default if req.default is not None else ""
        if req.required:
            lines += ["# (required)", f"{req.name}={default_val}", ""]
        else:
            lines += ["# (optional)", f"# {req.name}={default_val}", ""]
    return "\n".join(lines).rstrip() + "\n"


# Source staging — git clone or local directory

_GITHUB_SHORTHAND_RE = re.compile(r"^github\.com/[\w.-]+/[\w.-]+/?$")


def _looks_like_git_url(s: str) -> bool:
    """Any http(s) URL is a git repo — git is the only remote transport (no tar.gz URLs)."""
    s = s.strip()
    return (
        s.endswith(".git")
        or s.startswith(("git@", "ssh://", "git://", "http://", "https://"))
        or bool(_GITHUB_SHORTHAND_RE.match(s))
    )


def _git_clone(url: str, dest: Path) -> None:
    if _GITHUB_SHORTHAND_RE.match(url):
        url = f"https://{url.rstrip('/')}"
    from hermes_cli.git_credentials import run_git_with_credential_fallback
    try:
        result = run_git_with_credential_fallback(
            ["git", "clone", "--depth", "1", url, str(dest)], url, env=noninteractive_git_env(),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as exc:
        raise DistributionError("git is required for git-URL installs") from exc
    if result.returncode != 0:
        raise DistributionError(f"git clone failed: {(result.stderr or '').strip()}")


def _stage_source(source: str, workdir: Path) -> tuple[Path, str, str | None]:
    """Resolve *source* to ``(staged_dir, provenance, revision)``: git URLs are shallow-cloned into
    *workdir* (``.git`` removed); a local directory is used in place."""
    src_str = source.strip()
    if _looks_like_git_url(src_str):
        staged, provenance = workdir / "clone", src_str
        _git_clone(src_str, staged)
        revision = read_git_head(staged) or "HEAD"
        # Not ``ignore_errors``: a half-deleted ``.git`` (read-only objects on Windows) would
        # otherwise be copied into the profile as distribution content (#117184).
        rmtree_readonly(staged / ".git")
        missing = (
            f"No {MANIFEST_FILENAME} at the root of {src_str!r}. "
            "This repository is not a Hermes profile distribution."
        )
    elif (path_guess := Path(src_str).expanduser()).is_dir():
        staged = path_guess.resolve()
        provenance = str(staged)
        revision = None
        missing = (
            f"No {MANIFEST_FILENAME} in {path_guess}. "
            "A local-directory source must contain a distribution.yaml at its root."
        )
    else:
        raise DistributionError(
        f"Cannot resolve distribution source: {source!r}. "
        "Expected a git URL (e.g. github.com/user/repo) or a local directory."
    )
    if not (staged / MANIFEST_FILENAME).is_file():
        raise DistributionError(missing)
    return staged, provenance, revision


def _reject_distribution_symlinks(staged: Path) -> None:
    """Reject symlinks before reading or copying distribution files."""
    for entry in staged.rglob("*"):
        if not entry.is_symlink():
            continue
        try:
            rel = entry.relative_to(staged)
        except ValueError:
            rel = entry
        raise DistributionError(f"Profile distributions cannot contain symlinks: {rel}")


# Install

@dataclass
class InstallPlan:
    """Summary of what an install will do, surfaced for user confirmation."""
    manifest: DistributionManifest
    staged_dir: Path
    provenance: str
    target_dir: Path
    existing: bool  # True if target profile already exists (update path)
    preserves_config: bool = True
    has_cron: bool = False
    revision: str | None = None
    left_out: list[str] = field(default_factory=list)  # shipped settings the recipient has to make


def _has_cron_jobs(staged: Path) -> bool:
    return staged.joinpath(*_CRON_STORE_REL).is_file()


def plan_install(source: str, workdir: Path, override_name: Optional[str] = None) -> InstallPlan:
    """Stage *source* and produce a plan describing what install would do."""
    staged, provenance, revision = _stage_source(source, workdir)
    return _plan_install(staged, provenance, override_name, revision=revision)


def _plan_install(staged: Path, provenance: str, override_name: str | None, *,
                  revision: str | None, target_dir: Path | None = None, catalog_id: str = "") -> InstallPlan:
    from hermes_cli.profiles import _canon_valid, get_profile_dir
    from hermes_cli.version_info import get_version_info

    _reject_distribution_symlinks(staged)
    data = _manifest_data(staged)
    if data is None:
        raise DistributionError(
            f"No {MANIFEST_FILENAME} found at the distribution root — this source is not a Hermes distribution."
        )
    manifest = DistributionManifest.from_dict(data, catalog=bool(catalog_id), installing=bool(catalog_id))
    if manifest.catalog_id:
        raise MarketplaceUpdateRequired("Use Agents Marketplace, not an installed copy, as the source.")
    if not catalog_id and _written_as_agent(data):
        _refuse_unread_setup(data)
    if catalog_id and manifest.name != catalog_id:
        raise DistributionManifestError("Distribution name does not match the catalog entry")
    check_hermes_requires(manifest.hermes_requires, get_version_info().base_version)  # fail fast
    try:
        canon = _canon_valid(override_name or manifest.name)
    except ValueError as exc:
        if not catalog_id:
            raise
        raise DistributionManifestError(str(exc)) from exc
    if canon == "default":
        raise DistributionError(
            "Cannot install a distribution as 'default' — that is the built-in "
            "root profile (~/.hermes).  Pass --name <name> to install under a new profile."
        )
    manifest.name = canon
    manifest.source = provenance
    # Stamped once here so both fresh install and update propagate a fresh timestamp.
    manifest.installed_at = datetime.now(UTC).isoformat(timespec="seconds")
    existing = False
    if target_dir is None:
        target_dir = get_profile_dir(canon)
        existing = target_dir.is_dir()
    return InstallPlan(
        revision=revision,
        manifest=manifest, staged_dir=staged, provenance=provenance, target_dir=target_dir, existing=existing,
        preserves_config=existing, has_cron=_has_cron_jobs(staged),
    )


def _owned_entries(staged: Path, manifest: DistributionManifest):
    """Yield ``(src, rel_parts)`` for every staged path the distribution owns."""
    explicit_owned = [p for p in (p.strip().strip("/") for p in manifest.distribution_owned) if p]
    if manifest.catalog_id:
        # A reviewed package is not a full profile export. In particular it cannot seed
        # plugins/, profile.yaml, local MCP configuration, or a checkout's .git metadata.
        allowed = ("SOUL.md", "config.yaml", "avatar.webp", "skills", "cron", "cron/jobs.json", "LICENSE",
                   MANIFEST_FILENAME)
        if any(path not in allowed for path in explicit_owned):
            raise DistributionManifestError("Unexpected distribution_owned path in a catalog package")
        explicit_owned = explicit_owned or ["SOUL.md", "config.yaml", "avatar.webp", "skills", "cron/jobs.json"]
        # A licence's notice goes wherever the copy goes, whatever the package lists.
        explicit_owned = [*dict.fromkeys([*explicit_owned, "LICENSE"])]
    if not explicit_owned:
        # Legacy: no allowlist means the whole payload (minus USER_OWNED_EXCLUDE) is owned.
        # Do NOT narrow to DEFAULT_DIST_OWNED — existing distributions ship arbitrary extra
        # top-level paths without declaring them.
        for entry in staged.iterdir():
            if (entry.name not in USER_OWNED_EXCLUDE and not _is_installer_owned_path((entry.name,))
                    and not _market_files("", (entry.name,))):
                yield entry, (entry.name,)
        return
    # Path-aware allowlist: copy exactly the declared paths.
    for rel in explicit_owned:
        try:
            rel_parts = tuple(normalize_archive_parts(rel))
        except ValueError:
            continue
        if rel_parts[0] in USER_OWNED_EXCLUDE or _is_installer_owned_path(rel_parts):
            continue
        if not manifest.catalog_id and _market_files("", rel_parts):
            continue
        src = staged.joinpath(*rel_parts)
        if src.exists():
            yield src, rel_parts


def _remove_existing(path: Path) -> None:
    """Remove one destination entry without following a destination symlink."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        # Covers files, dangling/any symlinks, fifos and sockets alike.
        path.unlink()


def _updated_regular_file_mode(previous_mode: int, source_mode: int) -> int:
    """Keep each recipient access class while taking executable intent from the source."""
    executable_classes = 0
    for class_mask, execute_bit in ((0o700, 0o100), (0o070, 0o010), (0o007, 0o001)):
        if previous_mode & class_mask:
            executable_classes |= execute_bit
    return (previous_mode & 0o666) | (source_mode & executable_classes)


def _installed_stat(path: Path) -> os.stat_result | None:
    """``lstat`` of an installed entry; ``None`` when there is none or its directory may not be searched."""
    try:
        return path.lstat()
    except OSError:
        return None


def _chown(path: Path, uid: int, gid: int) -> bool:
    try:
        os.chown(path, uid, gid, follow_symlinks=False)
    except OSError:
        return False
    return True


def _may_read(uid: int, gid: int, mode: int) -> bool:
    """Whether account *uid* can read an entry of group *gid* that it does not own. *mode*'s group bits decide
    for a member of the group, the others' bits for anyone else."""
    needed = 0o5 if stat.S_ISDIR(mode) else 0o4
    by_group, by_others = (mode >> 3) & needed == needed, mode & needed == needed
    if uid == 0 or by_group == by_others:
        return uid == 0 or by_others
    import pwd  # POSIX only
    try:
        account = pwd.getpwuid(uid)
        return by_group if gid in os.getgrouplist(account.pw_name, account.pw_gid) else by_others
    except (KeyError, OSError):
        return False  # an account this host does not know may be on either side


def _keep_installed_access(new: Path, old: Path, *, drop: int = 0) -> bool:
    """Give the staged *new* the group, owner and access bits of the installed *old*; ``False`` when *old*
    is missing, a link or another kind of entry. The owner keeps full access to directories, which the swap
    and the next update need. *drop* names mode bits the entry loses in any case."""
    was, now = _installed_stat(old), new.lstat()
    if was is None or stat.S_IFMT(was.st_mode) != stat.S_IFMT(now.st_mode):
        return False
    mode = stat.S_IMODE(was.st_mode) & ~drop
    if now.st_gid != was.st_gid and not _chown(new, -1, was.st_gid):
        # The group bits were for the old group. The updater's group had, and keeps, the access of everyone else.
        mode = mode & ~(stat.S_ISGID | stat.S_IRWXG) | (mode & stat.S_IRWXO) << 3
    # Between the chowns: the first can clear setgid, and after the second *new* may not be ours to change.
    new.chmod(mode | stat.S_IRWXU if stat.S_ISDIR(now.st_mode)
              else _updated_regular_file_mode(mode, stat.S_IMODE(now.st_mode)))
    if (now.st_uid != was.st_uid and not _chown(new, was.st_uid, -1)
            and not _may_read(was.st_uid, was.st_gid, stat.S_IFMT(now.st_mode) | mode)):
        raise DistributionError(
            f"{old} belongs to another account; replacing it could lock that account out. "
            "Run the update as that account."
        )
    return True


def _settle_access(new: Path, old: Path | None, folder: os.stat_result) -> None:
    """:func:`_keep_installed_access` for the staged *new* and everything in it. Entries that were not
    installed keep their source mode; in a setgid *folder* they join its group, as if created there."""
    if old is None or not _keep_installed_access(new, old):
        old = None  # nothing below was installed; a link here must not be followed
        if folder.st_mode & stat.S_ISGID:
            _chown(new, -1, folder.st_gid)
            if new.is_dir():
                new.chmod(stat.S_IMODE(new.lstat().st_mode) | stat.S_ISGID)
    if new.is_dir():
        for child in new.iterdir():
            _settle_access(child, old / child.name if old is not None else None, new.lstat())


def _make_owner_writable(path: Path) -> None:
    """A read-only package (the Nix store) lends its content, not its modes: the copy is the user's."""
    for entry in (path, *path.rglob("*")):
        mode = entry.stat().st_mode
        if not mode & stat.S_IWUSR:
            entry.chmod(stat.S_IMODE(mode) | stat.S_IWUSR)


def _replace_entry(src: Path, dest: Path, ignore: Callable | None = None) -> None:
    """Replace *dest* with *src* wholesale so files retired upstream disappear and
    file<->directory transitions cannot raise or leave stale content behind.

    The entry is copied beside *dest* and swapped in, so a copy or swap that fails
    part-way (a Windows file lock, say) leaves the existing *dest* in place. Both the
    staged copy and the old entry sit in ``DIST_SWAP_DIR``, which skill scanners skip."""
    holder = dest.parent / DIST_SWAP_DIR
    token = uuid.uuid4().hex
    outer = None
    if dest.name.casefold() == DIST_SWAP_DIR or os.path.lexists(holder):
        # The name is taken by *dest*, by the user's own file or by an earlier update's leftover, which may be
        # another account's. Scanners skip only the exact name.
        outer = dest.parent / f"{DIST_SWAP_DIR}-{token}"
        outer.mkdir()
        holder = outer / DIST_SWAP_DIR
    label = dest.name[:32]
    staging = holder / f"{label}.staging-{token}"
    backup = holder / f"{label}.old-{token}"
    holder.mkdir(exist_ok=True)
    try:
        if src.is_dir():
            shutil.copytree(src, staging, ignore=ignore)
        else:
            shutil.copy2(src, staging)
        _make_owner_writable(staging)
        _settle_access(staging, dest, dest.parent.stat())
        if os.path.lexists(dest):
            dest.rename(backup)
        try:
            staging.rename(dest)
        except BaseException:
            if os.path.lexists(backup):
                backup.rename(dest)
            raise
        with contextlib.suppress(OSError):
            _remove_existing(backup)  # the new tree is in place; a locked leftover must not fail the install
    finally:
        with contextlib.suppress(OSError):
            _remove_existing(staging)
        with contextlib.suppress(OSError):
            holder.rmdir()  # kept while it still holds a leftover
            if outer is not None:
                outer.rmdir()


def _copy_profile_yaml(src: Path, dest: Path) -> None:
    """Copy a package's ``profile.yaml`` without its ``catalog_*`` keys: only a Marketplace Add may say
    that a profile is a catalog agent. A file Hermes cannot read as settings is left out, because what
    it claims cannot be checked."""
    from hermes_cli.profiles import _load_yaml_dict
    from utils import atomic_yaml_write

    data = _load_yaml_dict(src)
    if data is None:
        return
    kept = {key: value for key, value in data.items() if not str(key).startswith("catalog_")}
    if len(kept) == len(data):
        _replace_entry(src, dest)
        return
    with tempfile.TemporaryDirectory(prefix="hermes_dist_profile_") as tmp:
        stripped = Path(tmp) / dest.name
        atomic_yaml_write(stripped, kept, sort_keys=False, default_flow_style=False, create_mode=0o644)
        _replace_entry(stripped, dest)


def _shipped_cron_store(entries: list[tuple[Path, tuple[str, ...]]]) -> Optional[Path]:
    """Return the staged ``cron/jobs.json`` when the distribution owns it (via ``cron/`` or exactly)."""
    for src, rel_parts in entries:
        if rel_parts == _CRON_STORE_REL:
            return src
        if rel_parts == _CRON_STORE_REL[:1] and (src / _CRON_STORE_REL[1]).is_file():
            return src / _CRON_STORE_REL[1]
    return None


def _merge_cron_store(src: Path, home: Path, *, expected_ids: set[str] | None = None,
                      recipient: Path | None = None) -> None:
    """Merge a distribution's cron store into profile *home* by job id; new jobs arrive paused.

    Nothing is written when a shipped job cannot be scheduled (unparseable schedule, past
    one-shot for a job the installer resumed); the error names the job."""
    from cron import jobs as cron_jobs
    from cron.job_definition import import_job_definitions

    dest = (recipient or home).joinpath(*_CRON_STORE_REL)
    try:
        with tempfile.TemporaryDirectory(prefix="hermes_dist_cron_") as tmp:
            staged_store = Path(tmp) / "cron"
            staged_store.mkdir()
            shutil.copy2(src, staged_store / "jobs.json")
            with cron_jobs.use_cron_store(tmp):
                jobs = cron_jobs.load_jobs()
                if expected_ids is not None and (
                    len(jobs) != len(expected_ids) or any(not isinstance(job.get("id"), str) for job in jobs)
                    or {job["id"] for job in jobs} != expected_ids
                ):
                    raise DistributionManifestError("Marketplace routines must match cron/jobs.json ids exactly")
                shipped = {job["id"]: job for job in jobs if isinstance(job, dict) and job.get("id")}
        with cron_jobs.use_cron_store(home):
            import_job_definitions(
                shipped, paused_reason="Installed from a profile distribution; review it, then resume.")
    except (RuntimeError, ValueError) as exc:
        # RuntimeError: load_jobs on a corrupt/unreadable store; ValueError: a job-labelled
        # unschedulable definition. OSError propagates as-is like every other copy step.
        raise DistributionError(f"Could not merge cron jobs into {dest}: {exc}") from exc


def _real_dir(base: Path, parts: tuple[str, ...]) -> Path:
    """Return ``base/parts`` as a chain of real directories.

    A user could have swapped an ancestor for a file; writing through it is impossible,
    so a file is replaced by a real directory. A symlinked ancestor is refused rather
    than silently unlinked: it is deliberate user configuration (a shared skills dir,
    say) and writing through it would land the payload outside the profile."""
    path = base
    for part in parts:
        path = path / part
        _refuse_symlink(path)
        if path.exists() and not path.is_dir():
            _remove_existing(path)
        path.mkdir(exist_ok=True)
    return path


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise DistributionError(
            f"{path} is a symlink; refusing to replace it — remove the link "
            "(or replace it with a real directory) and re-run"
        )


def _is_container(path: Path, rel: tuple[str, ...]) -> bool:
    """A container of roots, not a root itself. Under ``skills/`` that is a dir with no
    SKILL.md in it or above it (a category, whatever metadata it ships: DESCRIPTION.md,
    README.md, LICENSE; a dir inside a skill, like its ``scripts/``, belongs to that skill);
    elsewhere, a dir holding no files other than DESCRIPTION.md and dotfiles."""
    if not path.is_dir():
        return False
    if rel[0] == "skills":
        return not any((p / "SKILL.md").is_file() for p in (path, *path.parents[: len(rel) - 1]))
    return not any(
        p.is_file() and p.name != "DESCRIPTION.md" and not p.name.startswith(".") for p in path.iterdir()
    )


def _merge_dir(src: Path, dest: Path, rel: tuple[str, ...], ignore: Callable | None = None) -> None:
    """Merge authored roots while leaving runtime-owned nested state untouched."""
    for child in src.iterdir():
        parts = (*rel, child.name)
        if _is_installer_owned_path(parts) or (ignore and ignore("", (child.name,))):
            continue
        if parts == _CRON_STORE_REL:
            continue  # merged up front by _copy_dist_payload
        if _merges_per_root(child, parts):
            _merge_dir(child, _real_dir(dest, (child.name,)), parts, ignore)
        else:
            _replace_entry(child, dest / child.name, ignore)


def _refuse_symlinked_containers(src: Path, dest: Path, rel: tuple[str, ...]) -> None:
    for child in src.iterdir():
        parts = (*rel, child.name)
        if _is_installer_owned_path(parts):
            continue
        if _merges_per_root(child, parts):
            _refuse_symlink(dest / child.name)
            _refuse_symlinked_containers(child, dest / child.name, parts)
        else:
            _refuse_store_ancestor_replacement(dest / child.name, parts)


def _refuse_store_ancestor_replacement(dest: Path, rel_parts: tuple[str, ...]) -> None:
    """A payload file where the profile has a directory that holds credential stores
    (``platforms`` shipped as a file over ``platforms/``) would be a whole-directory replace,
    taking ``platforms/pairing`` with it. Refused before the first write. Only called for entries
    ``_merges_per_root`` rejected, so a store ancestor reaching here is a file."""
    if profile_path_contains_private_store(rel_parts) and dest.is_dir() and not dest.is_symlink():
        raise DistributionError(
            f"{dest} is a directory that holds credential stores, and the distribution ships a "
            f"file named {'/'.join(rel_parts)}; refusing to replace it"
        )


def _merges_per_root(src: Path, rel_parts: tuple[str, ...]) -> bool:
    """An owned top-level dir, or an owned container (``skills/research/``, see
    ``_is_container``), is merged per authored root instead of replaced whole, so skills the installer
    added to it (``hermes skills install`` and agent-created skills land in
    ``skills/<category>/``) survive. The pre-write symlink guard and the copy loop both
    use this, so the guard covers exactly what the copy merges. An ancestor of a credential
    store (``platforms`` of ``platforms/pairing``) is merged too, so replacing it whole can
    neither delete the installer's store nor plant the author's."""
    return src.is_dir() and (len(rel_parts) == 1 or _is_container(src, rel_parts)
                             or profile_path_contains_private_store(rel_parts))


def _refuse_symlinked_targets(target: Path, entries) -> None:
    """Refuse before the first write. The per-entry check in ``_real_dir`` fires mid-loop,
    after earlier entries were already replaced and before the manifest is rewritten,
    leaving a half-updated profile that fails identically on every retry."""
    for src, rel_parts in entries:
        # Directories are walked as containers, so the whole chain must be real;
        # a file only needs a real parent chain (a symlinked file is unlinked, not followed).
        depth = len(rel_parts) if src.is_dir() else len(rel_parts) - 1
        path = target
        for part in rel_parts[:depth]:
            path = path / part
            _refuse_symlink(path)
        if _merges_per_root(src, rel_parts):
            _refuse_symlinked_containers(src, path, rel_parts)
        else:
            _refuse_store_ancestor_replacement(path / rel_parts[-1], rel_parts)


def _copy_dist_payload(staged: Path, target: Path, manifest: DistributionManifest, preserve_config: bool,
                       *, revision: str | None, installing: bool = False) -> list[str]:
    """Copy distribution-owned files (see ``_owned_entries``) from *staged* into *target*.

    User-owned paths are never touched. ``config.yaml`` is replaced only when
    ``preserve_config`` is False (fresh install / ``--force-config``). ``.env.template`` lands
    as ``.env.EXAMPLE`` so it never shadows a real ``.env``.

    A top-level owned directory, and an owned container (``_is_container``), is merged per
    authored root. ``cron/jobs.json`` is special: it is one multi-record runtime store, so
    shipped definitions merge by job id instead of replacing the file.

    Returns the shipped settings left out of ``config.yaml`` (``reset_shared_consent``)."""
    from hermes_cli.config_backend import (
        drop_other_access, keeps_other_access, path_write_lock, require_file_tooling,
    )
    require_file_tooling("Profile distribution install")
    entries = list(_owned_entries(staged, manifest))
    for _, rel in entries:
        if rel[0].rstrip(" .").casefold() == "config.yaml" and rel != ("config.yaml",):
            raise ValueError(f"Use the exact distribution filename config.yaml, not {rel[0]!r}.")
    _refuse_symlinked_targets(target, entries)
    config = target / "config.yaml"
    shipped = next((src for src, rel in entries if rel == ("config.yaml",)), None)
    left_out: list[str] = []
    # Stay on the destination filesystem without reserving a new profile name.
    target.parent.mkdir(parents=True, exist_ok=True)
    staging_root = target if target.is_dir() else target.parent
    with tempfile.TemporaryDirectory(prefix=".dist-config-", dir=staging_root) as tmp:
        prepared = Path(tmp) / "config.yaml"
        recipient = read_consent_config(config)
        replace = shipped is not None and not (preserve_config and recipient is not None)
        if shipped is not None:
            shutil.copyfile(shipped, prepared)  # config-reader: ok — file tooling on the distribution source
            try:
                if replace:
                    left_out = reset_shared_consent(prepared, recipient)
                else:
                    read_consent_config(prepared)
            except InvalidConsentConfig as exc:
                location = (f"{redact_log_urls(manifest.source)} at {revision}: config.yaml"
                            if revision else str(shipped))
                if isinstance(exc.__cause__, OSError):
                    raise ValueError(
                        f"Could not read the staged copy of {location}: {exc.reason}. Retry the operation."
                    ) from None
                raise ValueError(
                    f"Could not read approvals in the distribution ({location}): {exc.reason}. "
                    "Correct the source or obtain a corrected release and retry."
                ) from None
        if replace:
            shutil.copymode(shipped, prepared)
            _make_owner_writable(prepared)
            drop_other_access(prepared)
            _keep_installed_access(prepared, config, drop=0 if keeps_other_access(config) else stat.S_IRWXO)
        expected_ids = _preflight_distribution(target, entries, manifest, installing, Path(tmp))
        fresh = not target.exists()
        if installing and fresh:
            clear_named_profile_deleted(target)
        target.mkdir(parents=True, exist_ok=True)
        # A writer can save during preparation. Recheck before the first live copy,
        # then serialize cooperating saves until the prepared config is in place.
        with path_write_lock(config, "config") if replace else contextlib.nullcontext():
            if replace and read_consent_config(config) != recipient:
                raise ValueError(f"{config} changed during the copy; retry the operation.")
            if installing:
                if not fresh:
                    clear_named_profile_deleted(target)
                _bootstrap_user_dirs(target)
            _copy_non_config_entries(entries, target, expected_ids, catalog=bool(manifest.catalog_id))
            if replace:
                os.replace(prepared, config)
    drop_other_access(config)

    # Emit .env.EXAMPLE from manifest if the staged tree didn't ship one
    if manifest.env_requires and not (target / ENV_EXAMPLE_FILENAME).exists():
        (target / ENV_EXAMPLE_FILENAME).write_text(_env_template_from_manifest(manifest), encoding="utf-8")

    # Make sure the manifest on disk reflects resolved name + source
    write_manifest(target, manifest)
    return left_out


def _preflight_distribution(target: Path, entries, manifest: DistributionManifest, installing: bool,
                            scratch: Path) -> set[str] | None:
    from hermes_cli.profiles import _PROFILE_DIRS

    yaml.safe_dump(manifest.to_dict(), sort_keys=False, default_flow_style=False)
    cron_store = _shipped_cron_store(entries)
    expected_ids = None
    if manifest.catalog_id and manifest.marketplace is not None:
        expected_ids = {routine.id for routine in manifest.marketplace.routines}
        if expected_ids and cron_store is None:
            raise DistributionManifestError("Marketplace routines require cron/jobs.json")
    required = _PROFILE_DIRS if installing else (["cron"] if cron_store else [])
    for name in required:
        path = target / name
        if os.path.lexists(path) and not path.is_dir():
            raise DistributionError(f"Expected a profile directory at {path}. Move the file aside and retry.")
    if cron_store is not None:
        # Exercise the scheduler's schedule checks without opening a live lock or
        # claiming a new profile. Never publish this snapshot: the scheduler must
        # merge the latest jobs itself, under its own lock, on the live filesystem.
        current = target.joinpath(*_CRON_STORE_REL)
        if current.exists():
            (scratch / "cron").mkdir()
            shutil.copyfile(current, scratch.joinpath(*_CRON_STORE_REL))
        _merge_cron_store(cron_store, scratch, expected_ids=expected_ids, recipient=target)
    return expected_ids


def _copy_non_config_entries(entries, target: Path, expected_ids: set[str] | None, *, catalog: bool) -> None:
    # The cron merge runs first: it is the one step that can reject shipped content
    # (an unschedulable job), and rejecting before any file is replaced keeps the profile whole.
    cron_store = _shipped_cron_store(entries)
    if cron_store is not None:
        _real_dir(target, _CRON_STORE_REL[:-1])
        _merge_cron_store(cron_store, target, expected_ids=expected_ids)

    ignore = None if catalog else _market_files
    # The shipped manifest goes last: it has no ``source``, which a retry after a failure here needs.
    for src, rel_parts in sorted(entries, key=lambda entry: entry[1] == (MANIFEST_FILENAME,)):
        if rel_parts == _CRON_STORE_REL:
            continue
        if len(rel_parts) == 1:
            name = rel_parts[0]
            if name == ENV_TEMPLATE_FILENAME:
                # _replace_entry unlinks first so copy2 cannot write through a symlinked .env.EXAMPLE.
                _replace_entry(src, target / ENV_EXAMPLE_FILENAME)
                continue
            if name == "config.yaml":
                continue
            if _opened_name(name) == "profile.yaml" and src.is_file():
                _copy_profile_yaml(src, target / name)
                continue
        if _merges_per_root(src, rel_parts):
            _merge_dir(src, _real_dir(target, rel_parts), rel_parts, ignore)
            continue
        _replace_entry(src, _real_dir(target, rel_parts[:-1]) / rel_parts[-1], ignore)


def _bootstrap_user_dirs(target: Path) -> None:
    """Create the bootstrap dirs a fresh profile expects (same set as ``create_profile``)."""
    from hermes_cli.profiles import _PROFILE_DIRS
    for d in _PROFILE_DIRS:
        (target / d).mkdir(parents=True, exist_ok=True)


def _require_plugin_review(manifest: DistributionManifest) -> None:
    required = [plugin.name for plugin in manifest.plugins if plugin.required]
    if required:
        raise PluginReviewRequired(
            f"Review required plugins in Agents Marketplace before installing: {', '.join(required)}."
        )


def _check_staging_target(plan: InstallPlan) -> None:
    from hermes_cli.profiles import _get_profiles_root
    from hermes_cli.profiles_initialization import is_profile_staging

    _refuse_symlink(plan.target_dir)
    target = plan.target_dir.resolve()
    profiles = _get_profiles_root().resolve()
    if target.is_relative_to(plan.staged_dir.resolve()):
        raise DistributionError("The staging target must be outside the reviewed package")
    if target in (profiles, profiles.parent) or (
        target.is_relative_to(profiles) and not target.relative_to(profiles).parts[0].startswith(".")
    ):
        raise DistributionError("Use a private staging directory, not a live profile path")
    if not target.exists() or (target.is_dir() and not any(target.iterdir())):
        return
    # create_profile prepares a layout (including a placeholder .env and SOUL.md) on
    # its hidden staging tree before calling a package's prepare hook. Not an update.
    if (target.parent != profiles or not is_profile_staging((profiles.name, target.name))
            or not target.name.startswith(f".{plan.manifest.name}.staging-") or not target.is_dir()
            or (target / MANIFEST_FILENAME).exists() or _has_cron_jobs(target)):
        raise DistributionError("Use an empty staging directory or a fresh, unpublished profile layout")
    _reject_distribution_symlinks(target)


def stage_distribution(
    staged_dir: Path, *, target_dir: Path, catalog_id: str, source: str, revision: str,
    subdir: str = "", override_name: str | None = None, reviewed_plugins: Sequence[PluginRequirement] = (),
) -> InstallPlan:
    """Materialize a reviewed package in a private empty directory or fresh profile staging layout.

    ``staged_dir`` is already the selected package root. The caller verifies the checkout,
    catalog pin, portable defaults and dependency review, keeps the tree private/stable,
    and owns cleanup, activation and publication. This function does not fetch, install
    plugins, publish a profile, create an alias or clear a deletion marker. ``subdir`` is
    recorded, never resolved again. ``reviewed_plugins`` is the complete declaration list
    the dependency planner reviewed, not an authorization to enable anything.
    """
    _validate_origin(catalog_id, source, revision, subdir)
    _refuse_symlink(staged_dir)
    plan = _plan_install(staged_dir, source, override_name, revision=revision,
                         target_dir=target_dir, catalog_id=catalog_id)
    _check_staging_target(plan)
    manifest = plan.manifest
    if list(reviewed_plugins) != manifest.plugins:
        raise PluginReviewRequired("Review the exact plugin requirements in Agents Marketplace before staging.")
    manifest.catalog_id, manifest.revision, manifest.subdir = catalog_id, revision, subdir
    _bootstrap_user_dirs(plan.target_dir)
    plan.left_out = _copy_dist_payload(plan.staged_dir, plan.target_dir, manifest, preserve_config=False,
                                       revision=plan.revision)
    return plan


def _has_catalog_receipt(target: Path, filename: str = "profile.yaml") -> bool:
    # Older Market profiles have the id only in profile.yaml. That receipt is a reason
    # to refuse a generic overwrite, never an authority for a repo, revision or update.
    from hermes_cli.profiles import _load_yaml_dict

    return "catalog_id" in (_load_yaml_dict(target / filename) or {})


def _refuse_removed_distribution(name: str, repo: str) -> None:
    from hermes_cli import agent_catalog

    cleaned = repo.partition("#")[0] if repo else ""
    if removed := agent_catalog.is_removed(name, cleaned):
        raise DistributionError(str(agent_catalog.RemovedAgentError(removed)))


def _plan_unless_removed(source: str, workdir: Path, override_name: str | None) -> InstallPlan:
    """:func:`plan_install`, refusing a recalled source before it is fetched and a recalled package after,
    by the name its author gave it rather than the local profile's."""
    _refuse_removed_distribution("", source)
    plan = plan_install(source, workdir, override_name=override_name)
    staged = read_manifest(plan.staged_dir)
    _refuse_removed_distribution(staged.name if staged is not None else plan.manifest.name, plan.provenance)
    return plan


def install_distribution(
    source: str, name: Optional[str] = None, force: bool = False, create_alias: bool = False
) -> InstallPlan:
    """Install a distribution from *source* into a new profile; returns the resolved plan.
    Use :func:`plan_install` first to preview + prompt."""
    from hermes_cli.profiles import check_alias_collision, create_wrapper_script
    with tempfile.TemporaryDirectory(prefix="hermes_dist_install_") as tmp:
        plan = _plan_unless_removed(source, Path(tmp), name)
        _require_plugin_review(plan.manifest)
        if plan.existing and not force:
            raise DistributionError(
                f"Profile '{plan.manifest.name}' already exists at {plan.target_dir}. "
                "Use `hermes profile update` to upgrade in place, or pass --force to overwrite."
            )

        # A generic --force can still repair an incomplete ordinary distribution.
        if plan.existing and (_has_catalog_receipt(plan.target_dir, MANIFEST_FILENAME)
                              or _has_catalog_receipt(plan.target_dir)):
            raise MarketplaceUpdateRequired("Update this agent through Agents Marketplace, not --force.")
        # Fresh install (or --force): config.yaml comes from the distribution. Roots the
        # payload does not ship are left alone either way, so --force keeps user skills.
        plan.left_out = _copy_dist_payload(plan.staged_dir, plan.target_dir, plan.manifest, preserve_config=False,
                                           revision=plan.revision, installing=True)
        if create_alias and check_alias_collision(plan.manifest.name) is None:
            create_wrapper_script(plan.manifest.name)
        return plan


def _existing_profile(profile_name: str) -> tuple[str, Path]:
    """Return ``(canonical_name, profile_dir)`` or raise if the profile doesn't exist."""
    from hermes_cli.profiles import _existing_profile_dir

    try:
        return _existing_profile_dir(profile_name)
    except FileNotFoundError as exc:
        raise DistributionError(str(exc)) from exc


def update_distribution(
    profile_name: str, force_config: bool = False, *,
    marketplace_update: Callable[[str, DistributionManifest], InstallPlan] | None = None,
) -> InstallPlan:
    """Re-pull generic distributions, preserving config unless ``force_config``.

    A managed update goes only to ``marketplace_update(canonical_name, current_manifest)``;
    the callback owns catalog resolution, review, preservation and publication. Never
    substitute a generic update if the callback is absent or fails.
    """
    canon, target = _existing_profile(profile_name)
    existing_manifest = read_manifest(target, installed=True)
    if existing_manifest is None:
        raise DistributionError(
            f"Profile '{canon}' is not a distribution (no {MANIFEST_FILENAME}). "
            "Only profiles installed via `hermes profile install` can be updated."
        )
    if existing_manifest.catalog_id:
        # Never re-clone the root of a pinned repository (or force-replace user config).
        if marketplace_update is None or force_config:
            raise MarketplaceUpdateRequired("Update this agent through Agents Marketplace.")
        return marketplace_update(canon, existing_manifest)
    if _has_catalog_receipt(target):
        raise MarketplaceUpdateRequired("Update this agent through Agents Marketplace.")
    if not existing_manifest.source:
        raise DistributionError(
            f"Profile '{canon}' has no recorded source.  Re-install with "
            "`hermes profile install <source> --name {canon} --force`."
        )
    with tempfile.TemporaryDirectory(prefix="hermes_dist_update_") as tmp:
        plan = _plan_unless_removed(existing_manifest.source, Path(tmp), canon)
        _require_plugin_review(plan.manifest)
        plan.preserves_config = not force_config
        plan.left_out = _copy_dist_payload(plan.staged_dir, plan.target_dir, plan.manifest,
                                           preserve_config=plan.preserves_config, revision=plan.revision)
        return plan


def describe_distribution(profile_name: str) -> dict[str, Any]:
    """Return a structured view of a profile's distribution metadata ({} if not a distribution)."""
    manifest = read_manifest(_existing_profile(profile_name)[1], installed=True)
    return {} if manifest is None else manifest.to_dict()
