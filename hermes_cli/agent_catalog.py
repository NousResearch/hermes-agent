"""Curated agent packages, with a pinned live feed and an offline, in-tree fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

import hermes_yaml as yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel
from typing_extensions import TypedDict

from agent.skill_utils import parse_frontmatter
from cron.jobs import parse_schedule
from hermes_cli import _startup_fast, plugin_catalog, profile_distribution
from hermes_cli.distribution_manifest import (
    ConnectorRequirement,
    KeepsExtra,
    McpServerRequirement,
    UnknownField,
    UnknownFields,
    manifest_version,
    newer_format,
    reviewed_plugin,
    undeclared_variables,
)
from hermes_cli.plugin_catalog import (
    _normalize_repo,
    _read_yaml,
    is_allowed_image_url,
    is_https_url,
)
from hermes_constants import (
    get_default_hermes_root,
    get_hermes_home,
    mkdir_under_hermes_home,
)
from tools.toolsets import CONFIGURABLE_TOOLSETS, TOOLSETS, UNLISTED_TOOLSETS
from utils import atomic_write_text

logger = logging.getLogger(__name__)
CATALOG_TIERS = ("official", "verified", "community")
CATALOG_CATEGORIES = (
    "engineering",
    "product",
    "operations",
    "sales",
    "marketing",
    "design",
    "research",
    "work",
    "everyday",
    "learning",
    "coaching",
    "general",
)
ALLOWED_AGENT_TOOLSETS = (
    frozenset(name for name, *_ in CONFIGURABLE_TOOLSETS) - UNLISTED_TOOLSETS
)
# Disclosure only: these are installable like any other listed toolset.
ELEVATED_AGENT_TOOLSETS = frozenset(
    {"terminal", "file", "code_execution", "browser", "computer_use"}
)
# Tried in order, as for plugins: the hermes-assets mirror, then the docs site itself.
LIVE_CATALOG_URLS = (
    "https://hermes-assets.nousresearch.com/api/agent-catalog.json",
    "https://hermes-agent.nousresearch.com/docs/api/agent-catalog.json",
)
LIVE_CATALOG_TTL_SECONDS = 6 * 60 * 60
LIVE_CATALOG_MAX_STALE_SECONDS = 24 * 60 * 60
LIVE_CATALOG_FAILURE_TTL_SECONDS = 60.0
_MAX_LIVE_BYTES = 8 * 1024 * 1024
_DOWNLOAD_DEADLINE_SECONDS = 60.0
_live_fetch_failed_until = 0.0

AgentName = Annotated[str, Field(pattern=r"^[a-z0-9_-]{1,64}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
EnvVarName = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]


class Starter(TypedDict):
    label: Text
    prompt: Text


class _Declaration(BaseModel):
    model_config = ConfigDict(
        frozen=True, alias_generator=to_camel, populate_by_name=True
    )


class ConnectorDecl(ConnectorRequirement):
    slug: Slug


class PluginDecl(_Declaration, KeepsExtra, extra="forbid"):
    name: Slug
    # Older feeds and packages carry a ref. It stays readable and is never installed.
    ref: str = Field(
        default="", pattern=r"^[0-9a-f]{40}$", exclude_if=lambda ref: not ref
    )
    title: str = ""
    description: str = ""
    required: StrictBool = True


class McpServerDecl(McpServerRequirement):
    name: Slug


class EnvDecl(_Declaration, extra="forbid"):
    name: EnvVarName
    description: str = ""
    required: StrictBool = True


class PlaybookDecl(_Declaration):
    name: Slug
    title: str = ""
    description: str = ""


class RoutineDecl(_Declaration):
    id: Slug
    name: Text
    schedule: Text
    description: str = ""
    prompt: str = Field(default="", exclude=True, repr=False)
    deliver: Text = "local"


class AgentContract(_Declaration):
    """Fields shared by the catalog listing and the installed agent manifest."""

    name: AgentName
    title: Text
    description: Text
    toolsets: list[str] = Field(min_length=1)
    job: str = ""
    not_my_job: str = ""
    connectors: list[ConnectorDecl] = Field(default_factory=list)
    plugins: list[PluginDecl] = Field(default_factory=list)
    mcp_servers: list[McpServerDecl] = Field(default_factory=list)
    env_requires: list[EnvDecl] = Field(default_factory=list)

    @model_validator(mode="after")
    def _declared_variables(self) -> AgentContract:
        names = [var.name for var in self.env_requires]
        if missing := undeclared_variables(self.mcp_servers, names):
            raise ValueError(
                f"Declare every MCP variable in env_requires: {', '.join(missing)}"
            )
        return self


class Routine(RoutineDecl):
    prompt: Text = Field(repr=False)
    skills: list[Slug] = Field(default_factory=list)


class _MarketFields(AgentContract):
    manifest_version: int = Field(default=1, exclude_if=lambda v: v == 1)
    version: str = ""
    requires_hermes: str = ""
    playbooks: list[PlaybookDecl] = Field(default_factory=list)
    instructions: str = ""
    starters: list[Starter] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class AgentPackage(_MarketFields):
    """Install inputs, not a wire response. Only the staged package has job prompts."""

    soul: str = Field(repr=False)
    category: str = ""
    routines: list[Routine] = Field(default_factory=list)


class AgentCatalogEntry(_MarketFields):
    # Empty only on a card that needs a newer Hermes. entry_from_mapping requires one otherwise.
    toolsets: list[str] = Field(default_factory=list)
    maintainer: Text
    tier: str
    category: str
    bundled: StrictBool = False
    routines: list[RoutineDecl] = Field(default_factory=list)
    repo: str = ""
    sha: str = ""
    subdir: str = ""
    image: str = ""
    docs_url: str = ""
    pack: str = ""
    _newer: bool = PrivateAttr(default=False)

    @property
    def needs_newer_hermes(self) -> bool:
        """Only the card was read: this Hermes cannot read what the agent needs."""
        return self._newer or newer_format(self.manifest_version)

    def require_supported(self) -> None:
        if self.needs_newer_hermes:
            raise profile_distribution.NewerHermesRequired()

    @property
    def first_party(self) -> bool:
        """Written by Nous and shipped with Hermes. ``bundled`` alone says only who hosts the copy."""
        return self.bundled and self.tier == "official"

    @field_validator("image")
    @classmethod
    def _image(cls, value: str) -> str:
        return value if is_https_url(value) and is_allowed_image_url(value) else ""

    @field_validator("docs_url")
    @classmethod
    def _docs(cls, value: str) -> str:
        return value if is_https_url(value) else ""


@dataclass(frozen=True)
class RemovedAgentEntry:
    name: str
    repo: str = ""
    reason: str = ""
    date: str = ""


class RemovedAgentError(ValueError):
    def __init__(self, removed: RemovedAgentEntry):
        super().__init__(
            removed.reason or f"Agent '{removed.name}' was removed from the catalog."
        )


def get_catalog_dir() -> Path:
    """``HERMES_BUNDLED_AGENT_CATALOG`` (sealed packaging, e.g. Nix) if it is a directory, else the
    ``agent-catalog/`` beside the code.

    The packager's own link is resolved here, because :func:`_inside` rejects a linked root.
    Links below the catalog are still rejected."""
    # health: allow HX002 -- a packager path like HERMES_BUNDLED_LOCALES, not a setting
    override = os.getenv("HERMES_BUNDLED_AGENT_CATALOG", "").strip()
    if override:
        packaged = Path(override).resolve()
        if packaged.is_dir():
            return packaged
        logger.warning(
            "HERMES_BUNDLED_AGENT_CATALOG is not a directory (%s); using the source catalog",
            override,
        )
    return Path(_startup_fast.project_root_str()) / "agent-catalog"


def _valid_source(entry: AgentCatalogEntry) -> bool:
    if entry.bundled and entry.tier not in ("official", "community"):
        return False
    if not entry.bundled or entry.repo:
        if (
            not entry.repo.startswith("https://")
            or not is_https_url(entry.repo)
            or urlsplit(entry.repo).username is not None
        ):
            return False
    if (not entry.bundled or entry.sha) and not re.fullmatch(
        r"[0-9a-f]{40}", entry.sha
    ):
        return False
    # A sparse checkout path is also written as a line in Git's sparse-checkout file.
    return not entry.subdir or (
        re.fullmatch(r"[A-Za-z0-9._/-]+", entry.subdir) is not None
        and not any(part in ("", ".", "..") for part in entry.subdir.split("/"))
    )


def _reviewed_plugins(
    plugins: list[PluginDecl], *, live: bool = False, keep_unknown: bool = False
) -> list[PluginDecl]:
    """Require a listed, unrecalled plugin. Never fetch unless ``live`` is set
    (for pinned Add/Update reads), or trust package copy. ``keep_unknown`` is for cards:
    a plugin newer than this copy's catalog stays on the card under its bare name."""
    if not plugins:
        return []
    if len({p.name for p in plugins}) != len(plugins):
        raise ValueError("Duplicate plugin declaration")
    if any(p.unsupported for p in plugins):
        # An entry this Hermes cannot fully read is never looked up.
        known = iter(
            _reviewed_plugins(
                [p for p in plugins if not p.unsupported],
                live=live,
                keep_unknown=keep_unknown,
            )
        )
        return [
            p.model_copy(update={"title": p.name, "description": ""})
            if p.unsupported
            else next(known)
            for p in plugins
        ]
    removed = (
        plugin_catalog.resolved_removed_entries()
        if live
        else plugin_catalog.cached_removed_entries()
    )
    items = []
    cached = None
    if live:
        # The one catalog Setup reads. A saved copy can predate a plugin, so look once more.
        cached = {p.name: p for p in plugin_catalog.load_catalog_live()}
        if (
            any(p.name not in cached for p in plugins)
            and plugin_catalog.refresh_live_catalog_early()
        ):
            removed = plugin_catalog.resolved_removed_entries()
            cached = {p.name: p for p in plugin_catalog.load_catalog_live()}
    for plugin in plugins:
        # Avoid loading thousands of unrelated entries on every offline card read.
        path = plugin_catalog.get_catalog_dir() / f"{plugin.name}.yaml"
        item = (
            plugin_catalog.entry_from_mapping(_read_yaml(path), path.name)
            if not live and path.is_file()
            else None
        )
        if not item or item.name != plugin.name:
            if cached is None:
                cached = {p.name: p for p in plugin_catalog.load_catalog_cached() or []}
            item = cached.get(plugin.name)
        items.append(item)
    result = []
    for plugin, item in zip(plugins, items):
        if not item and keep_unknown:
            if plugin_catalog.match_removed(plugin.name, removed):
                raise ValueError("Plugin is not in the reviewed catalog")
            result.append(
                plugin.model_copy(update={"title": plugin.name, "description": ""})
            )
            continue
        if (
            not item
            or plugin_catalog.match_removed(item.name, removed)
            or plugin_catalog.match_removed(item.repo, removed)
        ):
            raise ValueError("Plugin is not in the reviewed catalog")
        result.append(
            plugin.model_copy(
                update={
                    "title": item.title or item.name,
                    "description": item.description,
                }
            )
        )
    return result


def _routine_preview(job: RoutineDecl) -> dict[str, str]:
    return job.model_dump(include={"id", "name", "schedule", "description", "deliver"})


# All that is read from a listing only a newer Hermes can add.
_CARD_FIELDS = (
    *("name", "title", "description", "maintainer", "tier", "category"),
    *("version", "repo", "sha", "subdir", "tags", "image"),
)
_LISTING_GROUPS = {
    "connectors": ConnectorDecl.model_fields,
    "mcp_servers": McpServerDecl.model_fields,
    "env_requires": EnvDecl.model_fields,
    "routines": RoutineDecl.model_fields,
}


def _card(data: dict[str, Any], version: int) -> AgentCatalogEntry:
    card = {k: data[k] for k in _CARD_FIELDS if k in data}
    if data.get("bundled") is True:
        card["bundled"] = True  # A hosted bundle has no pin. require_supported bars Add.
    entry = AgentCatalogEntry.model_validate({**card, "manifest_version": version})
    entry._newer = True
    return entry


def _withheld(toolsets: list[str]) -> set[str]:
    """Toolsets this Hermes has but no agent may list."""
    return set(toolsets) & (TOOLSETS.keys() | UNLISTED_TOOLSETS) - ALLOWED_AGENT_TOOLSETS


def _check_toolsets(toolsets: list[str], found: UnknownFields) -> None:
    """A toolset this Hermes has never heard of may come with a newer one."""
    unknown = set(toolsets) - ALLOWED_AGENT_TOOLSETS
    if unknown and not found.strict and not _withheld(toolsets):
        found.newer = True


def _listing(data: Any, found: UnknownFields) -> AgentCatalogEntry:
    if not isinstance(data, dict):
        return AgentCatalogEntry.model_validate(data)
    version = manifest_version(data)
    if not found.strict:
        data = {k: v for k, v in data.items() if k != "manifestVersion"}
    if newer_format(version):
        if found.strict:
            raise profile_distribution.NewerHermesRequired()
        return _card(data, version)
    names = AgentCatalogEntry.model_fields
    found.split(
        data, names if found.strict else {*names, *map(to_camel, names)}, "listing"
    )
    data = dict(data)
    groups = {**_LISTING_GROUPS, "plugins": PluginDecl.model_fields}
    if found.strict:
        groups |= {
            "playbooks": PlaybookDecl.model_fields,
            "starters": Starter.__annotations__,
        }
    for group, known in groups.items():
        for key in {group, to_camel(group)} & data.keys():
            data[key] = (
                found.plugins(data[key], known)
                if group == "plugins"
                else found.refuse(data[key], known, group)
            )
    entry = AgentCatalogEntry.model_validate(data)
    if not entry.toolsets:
        raise ValueError("A listing needs toolsets")
    _check_toolsets(entry.toolsets, found)
    found.mark(entry.plugins)
    return entry


def entry_from_mapping(
    data: Any, label: str = "entry", *, strict: bool = False, newer: bool = False
) -> AgentCatalogEntry | None:
    """A bad card should not make the rest of the catalog unavailable. One that is fine apart from
    what only a newer Hermes knows keeps its basic card.

    ``strict`` is for authors: an unknown field or a newer format raises and says which.
    ``newer`` says the package behind the listing already turned out to need a newer Hermes."""
    found = UnknownFields(strict, newer)
    try:
        entry = _listing(data, found)
        if entry.plugins:
            entry = entry.model_copy(
                update={"plugins": _reviewed_plugins(entry.plugins, keep_unknown=True)}
            )
        if any(job.prompt for job in entry.routines):
            routines = [job.model_copy(update={"prompt": ""}) for job in entry.routines]
            entry = entry.model_copy(update={"routines": routines})
        if found.newer:
            if _withheld(entry.toolsets):
                raise ValueError("A listed toolset is not for agents")
            entry = _card(data, entry.manifest_version)
    except (UnknownField, profile_distribution.NewerHermesRequired):
        raise
    except (OSError, ValueError, RecursionError):
        logger.warning("Agent catalog: invalid %s", label)
        return None
    if (
        entry.tier not in CATALOG_TIERS
        or entry.category not in CATALOG_CATEGORIES
        or not set(entry.toolsets) <= ALLOWED_AGENT_TOOLSETS
        or not _valid_source(entry)
    ):
        logger.warning(
            "Agent catalog: invalid tier, category, toolsets or source in %s", label
        )
        return None
    return entry


def _removed(data: Any) -> list[RemovedAgentEntry]:
    rows = data.get("removed") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return []
    return [
        RemovedAgentEntry(
            str(r.get("name") or ""),
            str(r.get("repo") or ""),
            str(r.get("reason") or ""),
            str(r.get("date") or ""),
        )
        for r in rows
        if isinstance(r, dict) and (r.get("name") or r.get("repo"))
    ]


def _tree_removals() -> list[RemovedAgentEntry]:
    path = get_catalog_dir() / "removed.yaml"
    return _removed(_read_yaml(path)) if path.is_file() else []


def load_in_tree_catalog() -> tuple[
    dict[str, AgentCatalogEntry], list[RemovedAgentEntry]
]:
    entries = {}
    for path in sorted(get_catalog_dir().glob("*.yaml")):
        if path.name != "removed.yaml" and (
            entry := _listed_entry(_read_yaml(path), path.name)
        ):
            entries[entry.name] = entry
    return entries, _tree_removals()


def _download_live_catalog(httpx: Any) -> bytes:
    return plugin_catalog.download_published_json(
        httpx,
        LIVE_CATALOG_URLS,
        _snapshot,
        _DOWNLOAD_DEADLINE_SECONDS,
        max_bytes=_MAX_LIVE_BYTES,
    )


def _live_cache_path() -> Path:
    return get_hermes_home() / "cache" / "agent-catalog.json"


def _snapshot(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("Unexpected live catalog payload")
    return data


def fetch_live_catalog(force: bool = False) -> dict[str, Any] | None:
    """Keep usable offline pins for one day, but never expire a known removal."""
    global _live_fetch_failed_until
    cache = _live_cache_path()
    cached = None
    try:
        age = time.time() - cache.stat().st_mtime
        cached = _snapshot(cache.read_bytes())
        if not force and age < LIVE_CATALOG_TTL_SECONDS:
            return cached
        if age > LIVE_CATALOG_MAX_STALE_SECONDS:
            cached["entries"] = []
    except (OSError, ValueError, RecursionError) as exc:
        logger.debug("Agent catalog: no readable cache: %s", exc)
    if not force and time.time() < _live_fetch_failed_until:
        return cached
    try:
        import httpx

        data = _snapshot(_download_live_catalog(httpx))
        removals = {(r.name, r.repo): r for r in _removed(cached) + _removed(data)}
        data["removed"] = [asdict(r) for r in removals.values()]
        mkdir_under_hermes_home(cache.parent)
        atomic_write_text(cache, json.dumps(data), tmp_prefix=f"{cache.name}.tmp-")
        _live_fetch_failed_until = 0.0
        return data
    except Exception as exc:
        logger.debug("Agent catalog: live fetch failed: %s", exc, exc_info=True)
        _live_fetch_failed_until = time.time() + LIVE_CATALOG_FAILURE_TTL_SECONDS
        return cached


def load_catalog(
    live: bool = True,
) -> tuple[dict[str, AgentCatalogEntry], list[RemovedAgentEntry]]:
    entries, removed = load_in_tree_catalog()
    if live and (data := fetch_live_catalog()):
        for index, raw in enumerate(data["entries"]):
            if entry := _listed_entry(raw, f"live entry {index}", hosted=True):
                entries[entry.name] = entry
        removed.extend(_removed(data))
    if live:
        removed.extend(_cached_removals(_root_home()))
    return entries, removed


def _matching(
    removed: list[RemovedAgentEntry], name: str, repo: str
) -> list[RemovedAgentEntry]:
    source = _normalize_repo(repo) if repo else ""
    return [
        r
        for r in removed
        if (name and r.name == name)
        or (source and r.repo and _normalize_repo(r.repo) == source)
    ]


def latest_removal(removed: list[RemovedAgentEntry]) -> RemovedAgentEntry | None:
    """The newest by date, whatever order the lists were read in. An undated one comes last."""
    return max(removed, key=lambda r: (r.date, r.reason, r.name, r.repo), default=None)


def _root_home() -> Path | None:
    """The root whose cache a named profile also reads; None when the bound home is no named profile
    of the active root, so an isolated ``HERMES_HOME`` never reaches the user's own."""
    root = get_default_hermes_root()
    parent = os.path.normcase(os.fspath(get_hermes_home().parent))
    return root if parent == os.path.normcase(os.fspath(root / "profiles")) else None


def _cached_removals(*homes: Path | None) -> list[RemovedAgentEntry]:
    """The removals these homes have saved. Never downloads, expires or writes any of them."""
    rows = []
    for home in dict.fromkeys(homes):
        if home is not None:
            try:
                saved = (home / "cache" / "agent-catalog.json").read_bytes()
                rows.extend(_removed(_snapshot(saved)))
            except (OSError, ValueError, RecursionError):
                continue
    return rows


def known_removals(
    name: str, repo: str = "", *, live: bool = True, home: Path | None = None
) -> list[RemovedAgentEntry]:
    """Each profile saves its own copy of the feed, so one can know of a removal another missed. Ask
    the bound profile, its root and *home*, the installed copy being judged."""
    fresh = _removed(fetch_live_catalog()) if live else []
    saved = _cached_removals(get_hermes_home(), _root_home(), home)
    return _matching([*_tree_removals(), *fresh, *saved], name, repo)


def is_removed(
    name: str, repo: str = "", *, live: bool = True, home: Path | None = None
) -> RemovedAgentEntry | None:
    return latest_removal(known_removals(name, repo, live=live, home=home))


def lookup_entry(name: str, *, live: bool = True) -> AgentCatalogEntry | None:
    # The installer checks both name and resolved repo so a removal is a 403, not a 404.
    entries, _ = load_catalog(live=live)
    return entries.get(name)


def _featured() -> dict[str, int]:
    path = get_catalog_dir().parent / "apps/shared/src/catalog-curation.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    featured = data.get("featured") if isinstance(data, dict) else None
    agents = featured.get("agents") if isinstance(featured, dict) else None
    if not isinstance(agents, list):
        return {}
    return {name: rank for rank, name in enumerate(agents, 1) if isinstance(name, str)}


def _inside(root: Path, relative: str | Path) -> Path:
    """Reject links, including dangling links and intermediate directory links."""
    if root.is_symlink():
        raise ValueError("Agent package root cannot be a symlink")
    path = root
    for part in Path(relative).parts:
        if part == ".." or "\\" in part or ":" in part or Path(part).anchor:
            raise ValueError("Path outside agent package")
        path /= part
        if path.is_symlink():
            raise ValueError("Agent packages cannot contain symlinks")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Path outside agent package")
    return path


def _manifest_data(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (yaml.YAMLError, ValueError, LookupError, RecursionError):
        raise ValueError("Invalid agent manifest") from None
    if not isinstance(data, dict):
        raise ValueError("An agent needs a manifest")
    return data


def _soul(root: Path) -> str:
    soul = _inside(root, "SOUL.md").read_text(encoding="utf-8-sig")
    if not soul.strip():
        raise ValueError("An agent needs a non-empty SOUL.md")
    return soul


def _by_id(
    rows: Any, fields: set[str], found: UnknownFields
) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError("Expected a list of routines")
    result = {}
    for row in found.refuse(rows, fields, "routines"):
        if (
            not isinstance(row, dict)
            or row.keys() - fields
            or not isinstance(row.get("id"), str)
        ):
            raise ValueError("Invalid Marketplace routine fields")
        if row["id"] in result:
            raise ValueError("Duplicate routine id")
        result[row["id"]] = row
    return result


_SCHEDULE_FIELDS = {
    "cron": {"kind", "expr", "display"},
    "interval": {"kind", "minutes", "display"},
}


def _schedule_text(job: dict[str, Any], found: UnknownFields) -> str:
    schedule = job.get("schedule")
    if isinstance(schedule, dict):
        kind = schedule.get("kind")
        if isinstance(kind, str) and kind in _SCHEDULE_FIELDS:
            (schedule,) = found.refuse([schedule], _SCHEDULE_FIELDS[kind], "routines")
        minutes = schedule.get("minutes")
        if schedule.get("kind") == "cron" and not schedule.keys() - {
            "kind",
            "expr",
            "display",
        }:
            value = schedule.get("expr")
            if not isinstance(value, str) or len(value.split()) != 5:
                raise ValueError("Expected a five-field routine schedule")
        elif (
            schedule.get("kind") == "interval"
            and type(minutes) is int
            and minutes > 0
            and not schedule.keys() - {"kind", "minutes", "display"}
        ):
            value = f"every {minutes}m"
        else:
            raise ValueError("Expected a recurring routine schedule")
        if schedule.get("display", value) != value:
            raise ValueError("Routine display does not match schedule")
    else:
        value = schedule
    if (
        not isinstance(value, str)
        or job.get("schedule_display", value) != value
        or not re.fullmatch(
            r"(?:every )?[1-9][0-9]*[mhd]|[0-9*/,-]+(?:\s+[0-9*/,-]+){4}", value
        )
    ):
        raise ValueError("Invalid recurring routine schedule")
    parse_schedule(
        value
    )  # Cron owns schedule validation. Preserve the authored display string.
    return value


def _market_routines(root: Path, summaries: Any, found: UnknownFields) -> list[Routine]:
    # load_jobs() repairs stores on disk. Review is a read-only join, never an import.
    path = _inside(root, "cron/jobs.json")
    store = (
        json.loads(path.read_text(encoding="utf-8-sig"))
        if path.exists()
        else {"jobs": []}
    )
    if not isinstance(store, dict) or set(store) != {"jobs"}:
        raise ValueError("Invalid Marketplace routine store")
    previews = _by_id(summaries, {"id", "description"}, found)
    jobs = _by_id(
        store.get("jobs"),
        {"id", "name", "prompt", "deliver", "schedule", "schedule_display", "skills"},
        found,
    )
    if jobs.keys() != previews.keys():
        raise ValueError("Marketplace routines must match the job store by id")
    routines = []
    for key, preview in previews.items():
        job = jobs[key]
        description = preview.get("description")
        if (
            not isinstance(description, str)
            or not description.strip()
            or job.get("deliver", "local") not in ("local", "inbox")
        ):
            raise ValueError("Invalid routine description or delivery")
        routines.append(
            Routine.model_validate(
                {
                    **job,
                    "schedule": _schedule_text(job, found),
                    "description": description,
                }
            )
        )
    return routines


def _market_playbooks(root: Path, market: dict[str, Any]) -> list[PlaybookDecl]:
    skills = {}
    folder = _inside(root, "skills")
    for path in sorted(folder.rglob("SKILL.md")):
        meta, _ = parse_frontmatter(path.read_text(encoding="utf-8-sig") + "\n")
        name = path.parent.name
        description = meta.get("description")
        if (
            path.parent == folder
            or meta.get("name") != name
            or name in skills
            or not isinstance(description, str)
            or not description.strip()
        ):
            raise ValueError("Invalid or duplicate Marketplace skill")
        skills[name] = PlaybookDecl(name=name, description=description)
    if "playbooks" not in market:
        return list(skills.values())
    if not isinstance(market["playbooks"], list):
        raise ValueError("Expected a list of playbooks")
    cards = [PlaybookDecl.model_validate(row) for row in market["playbooks"]]
    if len(cards) != len(skills) or {card.name for card in cards} != skills.keys():
        raise ValueError("Marketplace playbooks must match the catalog skills")
    return [
        card
        if "description" in card.model_fields_set
        else card.model_copy(update={"description": skills[card.name].description})
        for card in cards
    ]


def _distribution_package(
    root: Path, *, strict: bool = False, installing: bool = False, partial: bool = False
) -> AgentPackage:
    """``partial`` leaves out what only a newer Hermes reads, to check the rest. Never to install."""
    if _inside(root, "agent.yaml").exists() or _inside(root, "plugins").exists():
        raise ValueError(
            "An agent distribution cannot include agent.yaml or vendored plugins"
        )
    try:
        profile_distribution._reject_distribution_symlinks(root)
        manifest = profile_distribution.read_manifest(
            root, catalog=True, strict=strict, installing=installing, installed=partial
        )
    except profile_distribution.NewerHermesRequired:
        raise
    except profile_distribution.DistributionError:
        raise ValueError(
            "Invalid agent distribution or symlink in its contents"
        ) from None
    if manifest is None or manifest.marketplace is None:
        raise ValueError("Missing Marketplace distribution metadata")
    if (
        manifest.source
        or manifest.catalog_id
        or manifest.installed_at
        or manifest.distribution_owned
    ):
        raise ValueError("Catalog packages cannot set installation paths or provenance")
    data = manifest.to_dict()
    # Only known fields: an unknown one must not fill in a field of the package.
    market = manifest.marketplace.model_dump(exclude_unset=True)
    found = UnknownFields(strict)
    package = AgentPackage.model_validate(
        {
            **market,
            "manifest_version": manifest.manifest_version,
            "name": manifest.name,
            "version": manifest.version,
            "description": manifest.description,
            "requires_hermes": manifest.hermes_requires,
            "env_requires": data.get("env_requires", []),
            "plugins": [p.model_dump() for p in manifest.plugins],
            "mcp_servers": data.get("mcp_servers", []),
            "connectors": data.get("connectors", []),
            "soul": _soul(root),
            "playbooks": _market_playbooks(root, market),
            "routines": _market_routines(root, market.get("routines", []), found),
        }
    )
    skills = {book.name for book in package.playbooks}
    if any(not set(job.skills) <= skills for job in package.routines):
        raise ValueError("Routine uses an undeclared playbook")
    for plugin, declared in zip(package.plugins, manifest.plugins):
        plugin._extra, plugin._unsupported = declared.extra, declared.unsupported
    if installing:
        _check_toolsets(package.toolsets, found)
    if not partial:
        found.settle()
    return package


def _review(package: AgentPackage | AgentCatalogEntry) -> dict[str, Any]:
    # Compare what was reviewed, not display copy resolved separately from the plugin catalog.
    data = package.model_dump(
        include={*_MarketFields.model_fields, "category"} - {"plugins"}
    )
    data["plugins"] = [reviewed_plugin(p) for p in package.plugins]
    data["routines"] = [_routine_preview(job) for job in package.routines]
    return data


def _listed_entry(
    data: Any, label: str, *, hosted: bool = False
) -> AgentCatalogEntry | None:
    if not isinstance(data, dict) or data.get("bundled") is not True:
        return entry_from_mapping(data, label)
    try:
        name = data.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_-]{1,64}", name):
            raise ValueError("Invalid agent name")
        root = _inside(get_catalog_dir(), Path("bundled") / name)
        path = _inside(root, profile_distribution.MANIFEST_FILENAME)
        if path.exists():
            # A hosted copy (especially a stale one) cannot change what the
            # local package installs, or resurrect an invalid distribution.
            if hosted:
                return None
            mirrored = {"name", "version", "title", "category", "description", "tags"}
            listed = manifest_version(data)
            thin = {*mirrored, "maintainer", "tier", "bundled", "manifest_version"}
            if data.keys() - thin and not newer_format(listed):
                raise ValueError("Bundled agent does not match its catalog listing")
            newer = False
            try:
                package = _distribution_package(root)
            except profile_distribution.NewerHermesRequired:
                version = manifest_version(_manifest_data(path))
                if newer_format(version):
                    # Only the number of a newer package can be read, so its listing is the card.
                    return entry_from_mapping({**data, "manifest_version": version}, label)
                newer, package = True, _distribution_package(root, partial=True)
            review = _review(package)
            review["plugins"] = [
                {**p.model_dump(include={"name", "ref", "required"}), **p.extra}
                for p in package.plugins
            ]
            if newer_format(listed) or any(
                data.get(key, []) != review[key] for key in mirrored
            ):
                raise ValueError("Bundled agent does not match its catalog listing")
            return entry_from_mapping({**data, **review}, label, newer=newer)
    except (OSError, ValueError, RecursionError):
        logger.warning("Agent catalog: invalid bundled distribution in %s", label)
        return None
    return entry_from_mapping(data, label)


def _legacy_package(root: Path, entry: AgentCatalogEntry) -> AgentPackage:
    data = _manifest_data(_inside(root, "agent.yaml"))
    for key in ("manifest_version", "manifestVersion"):
        data.pop(key, None)  # The legacy format has no format number.
    package = AgentPackage.model_validate(
        {
            "version": entry.version,
            "requires_hermes": entry.requires_hermes,
            **data,
            "soul": _soul(root),
        }
    )
    if len({job.id for job in package.routines}) != len(package.routines):
        raise ValueError("Duplicate routine id")
    if not entry.bundled:
        # Legacy listings could add setup, but the checkout cannot supply a
        # different transport, dependency, routine or destination behind a card.
        setup = ("connectors", "plugins", "mcp_servers", "env_requires")
        for group in setup:
            if any(
                item not in getattr(entry, group) for item in getattr(package, group)
            ):
                raise ValueError("Agent setup does not match its catalog entry")
        if [_routine_preview(j) for j in package.routines] != [
            _routine_preview(j) for j in entry.routines
        ]:
            raise ValueError("Agent routines do not match the catalog")
        return package.model_copy(update={k: getattr(entry, k) for k in setup})
    servers = {server.name: server for server in package.mcp_servers}
    for server in entry.mcp_servers:
        current = servers.get(server.name)
        if current is None or (
            not current.url and not current.command and (server.url or server.command)
        ):
            servers[server.name] = server
    return package.model_copy(
        update={
            "connectors": package.connectors or entry.connectors,
            "plugins": _reviewed_plugins(package.plugins or entry.plugins),
            "mcp_servers": list(servers.values()),
            "env_requires": package.env_requires or entry.env_requires,
        }
    )


def _verify_distribution(
    root: Path, package: AgentPackage, entry: AgentCatalogEntry
) -> None:
    if _review(package) != _review(entry):
        raise ValueError("Agent distribution does not match its reviewed catalog entry")
    if not entry.bundled and any(
        _inside(root, name).exists() for name in ("mcp.json", "config.yaml")
    ):
        raise ValueError("Unreviewed agent configuration outside the catalog")


def read_market_package(
    root: Path, entry: AgentCatalogEntry, *, live: bool = True, strict: bool = False
) -> AgentPackage:
    """Check already-staged, pinned content against the review without executing or installing it.

    The caller owns source selection, pin checkout, removal checks and consent. A
    present distribution is authoritative; only its absence permits agent.yaml.
    """
    path = _inside(root, profile_distribution.MANIFEST_FILENAME)
    if not _valid_source(entry):
        raise ValueError("Invalid catalog source")
    entry.require_supported()
    try:
        if path.exists():
            package = _distribution_package(root, strict=strict, installing=not strict)
            _verify_distribution(root, package, entry)
            package = package.model_copy(
                update={"plugins": _reviewed_plugins(package.plugins, live=live)}
            )
        else:
            package = _legacy_package(root, entry)
    except (RecursionError, ValidationError):
        # A validation error may otherwise include raw job prompts or transport data.
        raise ValueError("Invalid agent package declarations") from None
    if package.name != entry.name:
        raise ValueError("Agent package name does not match its catalog entry")
    if not set(package.toolsets) <= set(entry.toolsets) & ALLOWED_AGENT_TOOLSETS:
        raise ValueError("Agent package requests unapproved toolsets")
    return package


def _bundled_playbooks(root: Path) -> list[PlaybookDecl]:
    skills = _inside(root, "skills")
    books = []
    for directory in sorted(skills.glob("*")):
        try:
            path = _inside(skills, Path(directory.name) / "SKILL.md")
            if not path.is_file():
                continue
            meta, _ = parse_frontmatter(path.read_text(encoding="utf-8-sig") + "\n")
            books.append(PlaybookDecl.model_validate(meta))
        except (OSError, ValueError):
            logger.warning(
                "Agent catalog: skipping unreadable playbook in %s", root.name
            )
    return books


def _bundled_preview(entry: AgentCatalogEntry) -> AgentCatalogEntry:
    """Fill missing previews only from local bundled assets, never a remote checkout."""
    root = _inside(get_catalog_dir(), Path("bundled") / entry.name)
    if _inside(root, profile_distribution.MANIFEST_FILENAME).exists():
        return entry
    path = _inside(root, "agent.yaml")
    manifest = _read_yaml(path) if path.is_file() else None
    data = entry.model_dump()
    if isinstance(manifest, dict):
        for key in (
            "job",
            "not_my_job",
            "connectors",
            "plugins",
            "mcp_servers",
            "env_requires",
        ):
            if key not in entry.model_fields_set and key in manifest:
                data[key] = manifest[key]
        if "routines" not in entry.model_fields_set:
            data["routines"] = manifest.get("routines", [])
    if "playbooks" not in entry.model_fields_set:
        data["playbooks"] = _bundled_playbooks(root)
    preview = AgentCatalogEntry.model_validate(data)
    # The dump leaves out which plugin entries are unsupported, so keep the listing's own.
    plugins = (entry if "plugins" in entry.model_fields_set else preview).plugins
    return preview.model_copy(
        update={"plugins": _reviewed_plugins(plugins, keep_unknown=True)}
    )


def catalog_entries_payload(
    *, live: bool = True, unsupported: dict[str, set[str] | None] | None = None
) -> list[dict[str, Any]]:
    """``unsupported`` collects, per agent, the plugins whose entry this Hermes cannot read,
    or None when only a newer Hermes can add the agent."""
    entries, removed = load_catalog(live=live)
    featured = _featured()
    cards = []
    for entry in entries.values():
        if _matching(removed, entry.name, entry.repo):
            continue
        if entry.bundled and not entry.needs_newer_hermes:
            try:
                entry = _bundled_preview(entry)
            except (OSError, ValueError):
                logger.warning(
                    "Agent catalog: cannot read bundled previews for %s", entry.name
                )
        # Routine prompts belong to the installation, not the preview. What a server runs, connects
        # to and is sent belongs here, in the published feed's shape: people read it before Add.
        card = entry.model_dump(
            by_alias=True,
            exclude={"mcp_servers", "routines", "plugins", "manifest_version"},
        )
        if entry.manifest_version != 1:
            card["manifest_version"] = entry.manifest_version
        if unsupported is not None:
            unsupported[entry.name] = (
                None
                if entry.needs_newer_hermes
                else {p.name for p in entry.plugins if p.unsupported}
            )
        # Setup resolves the commit. An older Desktop refuses a preview whose ref differs from it.
        card["plugins"] = [p.model_dump(exclude={"ref"}) for p in entry.plugins]
        card["mcpServers"] = [
            server.model_dump(
                include={
                    *("name", "description", "required", "url", "command"),
                    *("args", "headers", "env"),
                }
            )
            for server in entry.mcp_servers
        ]
        card["routines"] = [_routine_preview(job) for job in entry.routines]
        card["shaShort"] = entry.sha[:7]
        card["featured"] = featured.get(entry.name)
        cards.append(card)
    return cards
