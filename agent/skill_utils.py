"""Lightweight skill metadata utilities shared by prompt_builder and skills_tool.
Import-light by design: no tool registry or provider resolution at import time; the config
readers import hermes_cli's config modules on first use."""

import ast
import datetime
import hashlib
import logging
import os
import re
import stat
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

from hermes_constants import (
    get_config_path,
    get_skills_dir,
    get_subprocess_home,
)
# Stale-module bridge: a pre-handoff updater re-imports this file with the old root ``utils``
# still cached, and ``utils.files`` cannot load from it. See hermes_cli.stale_modules.
from hermes_cli.stale_modules import drop_stale_root_modules

drop_stale_root_modules()

from utils.files import content_digest

logger = logging.getLogger(__name__)

PLATFORM_MAP = {"macos": "darwin", "linux": "linux", "windows": "win32"}

# Where profile-distribution installs stage and set aside a dir they swap in (same parent, so the
# rename stays atomic); a backup a lock keeps there must never be discovered as a second copy.
DIST_SWAP_DIR = ".hermes-dist"

EXCLUDED_SKILL_DIRS = frozenset((
    ".git", ".github", ".hub", ".archive", ".curator_backups", ".locks", DIST_SWAP_DIR,
    ".venv", "venv", "node_modules", "site-packages", "__pycache__",
    ".tox", ".nox", ".pytest_cache", ".mypy_cache", ".ruff_cache",
))

# ``hermes skills repair-official --restore`` archives the directories it replaces here and lists each one
# (relative POSIX path per line) in the record file.
RESTORE_BACKUPS_DIR = ".restore-backups"
RESTORE_BACKUPS_RECORD = "replaced.txt"

# Progressive-disclosure support dirs inside a skill package: loaded explicitly
# via skill_view(skill, file_path=...), never scanned as standalone skills.
SKILL_SUPPORT_DIRS = frozenset(("references", "templates", "assets", "scripts"))

def is_excluded_skill_path(path, *, root: Optional[Path] = None) -> bool:
    """True if *path* should be skipped by skill scanners (VCS/dependency/cache
    dirs + support packages). Apply to every SKILL.md from a direct ``rglob``."""
    parts = PurePath(str(path)).parts
    return any(part in EXCLUDED_SKILL_DIRS for part in parts) or is_skill_support_path(path, root=root)


def is_skill_support_path(path, *, root: Optional[Path] = None) -> bool:
    """True if *path* is under a support dir sitting directly inside a skill root
    (``skills/scripts/foo`` stays discoverable: no ``SKILL.md`` above ``scripts``)."""
    path_obj = path if isinstance(path, Path) else Path(str(path))
    parts = path_obj.parts
    base = root if root is not None and not path_obj.is_absolute() else Path()
    # Only components before the leaf can be containing support directories.
    return any(
        part in SKILL_SUPPORT_DIRS and (base / Path(*parts[:idx]) / "SKILL.md").exists()
        for idx, part in enumerate(parts[:-1])
        if idx > 0
    )


def drop_replaced_restore_backups(skills_dir: Path, paths: list[str]) -> list[str]:
    """*paths* without the SKILL.md files in ``.restore-backups/`` that a repair replaced.

    The recorded copies stay hidden, also after the restored skill is uninstalled. An archived directory can
    hold the only copy of a skill the user nested inside it, so any other backup is hidden only while an
    active skill has its name (this also covers replaced copies archived before the record existed)."""
    backups_dir = os.path.join(str(skills_dir), RESTORE_BACKUPS_DIR)
    skill_mds = [p for p in paths if os.path.basename(p) == "SKILL.md"]
    backups = {p for p in skill_mds if p.startswith(os.path.join(backups_dir, ""))}
    if not backups:
        return paths
    try:
        record = Path(backups_dir, RESTORE_BACKUPS_RECORD).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        record = []
    hidden = backups & {os.path.join(backups_dir, *line.split("/"), "SKILL.md") for line in record if line}

    def declared(path: str) -> str:
        fallback = os.path.basename(os.path.dirname(path))
        header: list[str] = []
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as stream:
                for line in stream:  # every active skill is read here: stop at the end of the header
                    header.append(line)
                    if not header[0].startswith("---") or (len(header) > 1 and line.rstrip() == "---"):
                        break
        except OSError:
            return fallback
        return str(parse_frontmatter("".join(header))[0].get("name") or fallback)

    if nested := backups - hidden:
        active = {declared(p) for p in skill_mds if p not in backups}
        hidden |= {p for p in nested if declared(p) in active}
    return [p for p in paths if p not in hidden]


def iter_installed_skill_mds(root: Path) -> list[Path]:
    """Every SKILL.md of a direct ``rglob`` under *root*, minus excluded paths and replaced backups."""
    found = [str(md) for md in root.rglob("SKILL.md") if not is_excluded_skill_path(md)] if root.exists() else []
    return [Path(p) for p in drop_replaced_restore_backups(root, found)]


def can_read_skills() -> bool:
    """Only read local profile skills outside safe workers and host-restricted scopes."""
    from agent.safe_worker_policy import safe_worker_enabled
    from tools.context import host_feature_enabled

    return not safe_worker_enabled() and host_feature_enabled("skills")


_yaml_load_fn = None


def yaml_load(content: str):
    """Parse YAML with the shared safe loader, imported lazily."""
    global _yaml_load_fn
    if _yaml_load_fn is None:
        from hermes_yaml import safe_load
        _yaml_load_fn = safe_load
    return _yaml_load_fn(content)


def _frontmatter_end(content: str) -> Optional[re.Match]:
    """Closing fence of BOM-free *content* (offsets relative to ``content[3:]``), or None."""
    return re.search(r"\n---\s*\n", content[3:]) if content.startswith("---") else None


def frontmatter_block(content: str) -> str:
    """*content* up to and including its closing frontmatter fence, ``""`` without frontmatter.
    ``parse_frontmatter`` and ``may_declare_name`` answer the same frontmatter and verdict for the
    block as for the whole text, so a cache can keep the block instead of the skill body."""
    content = content.removeprefix("\ufeff")
    end_match = _frontmatter_end(content)
    return content[: end_match.end() + 3] if end_match else ""


def may_declare_name(content: str, name: str) -> bool:
    """False only when the frontmatter provably cannot parse to ``name: <name>``, so a lookup over a
    whole library parses YAML for plausible matches alone. A string scalar holds its value verbatim
    unless it uses escapes (``\\``, ``''``) or folds lines, which needs whitespace in the value."""
    content = content.removeprefix("\ufeff")
    end_match = _frontmatter_end(content)
    if not end_match:
        return False
    header = content[3 : end_match.start() + 3]
    return name in header or "\\" in header or "''" in header or not name or any(c.isspace() for c in name)


def _stringify_temporal(obj: Any, seen: Optional[dict[int, Any]] = None) -> Any:
    """Coerce YAML-parsed date/time values and mapping keys to ISO strings, recursively.

    PyYAML's SafeLoader turns unquoted ``date:``/``updated:`` frontmatter values
    into ``datetime.date``/``datetime.datetime`` objects, which are not JSON
    serializable. Every ``json.dumps`` of skill metadata downstream then raises
    ``TypeError: Object of type date is not JSON serializable``. Coerce them so
    frontmatter stays JSON-safe. (``datetime`` subclasses ``date``.) ``seen`` keeps YAML aliases shared:
    copying each one per use grows exponentially with nested anchors.
    """
    seen = {} if seen is None else seen
    if isinstance(obj, dict):
        if id(obj) not in seen:
            seen[id(obj)] = out = {}
            out.update((_stringify_temporal(k), _stringify_temporal(v, seen)) for k, v in obj.items())
        return seen[id(obj)]
    if isinstance(obj, list):
        if id(obj) not in seen:
            seen[id(obj)] = items = []
            items.extend(_stringify_temporal(v, seen) for v in obj)
        return seen[id(obj)]
    if isinstance(obj, (datetime.date, datetime.time)):
        return obj.isoformat()
    return obj


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter from markdown; returns (frontmatter_dict, body).
    Malformed YAML falls back to key:value line splitting. A leading UTF-8 BOM
    (Windows editors) is stripped first or it would defeat the ``---`` fence check."""
    content = content.removeprefix("\ufeff")
    end_match = _frontmatter_end(content)
    if not end_match:
        return {}, content
    yaml_content = content[3 : end_match.start() + 3]
    body = content[end_match.end() + 3 :]
    frontmatter: dict[str, Any] = {}
    try:
        parsed = yaml_load(yaml_content)
        if isinstance(parsed, dict):
            frontmatter = _stringify_temporal(parsed)
    except Exception:
        for line in yaml_content.strip().split("\n"):
            if ":" in line:
                key, value = line.split(":", 1)
                frontmatter[key.strip()] = value.strip()
    return frontmatter, body


def skill_matches_platform_list(platforms: Any) -> bool:
    """Return True when *platforms* is compatible with the current OS."""
    if not platforms:
        return True
    if not isinstance(platforms, list):
        platforms = [platforms]
    current = sys.platform
    for platform in platforms:
        normalized = str(platform).lower().strip()
        mapped = PLATFORM_MAP.get(normalized, normalized)
        if current.startswith(mapped):
            return True
    return False


def skill_matches_platform(frontmatter: dict[str, Any]) -> bool:
    """True when the skill's ``platforms:`` list (absent = all) matches this OS."""
    return skill_matches_platform_list(frontmatter.get("platforms"))


# An ``environments:`` tag is a *relevance* gate for offer surfaces (index,
# autocomplete, slash commands), not a compatibility gate: an explicit load
# (skill_view, --skills) always succeeds. Detection is cached per process.

_ENV_DETECT_CACHE: dict[str, bool] = {}


def _detect_kanban() -> bool:
    # Mirror tools/kanban_tools.py: a dispatcher-spawned worker (env vars, but
    # only when this execution OWNS the task — delegate children / in-process
    # cron see the worker's vars) or a profile opted into the kanban toolset.
    if os.getenv("HERMES_KANBAN_TASK") or os.getenv("HERMES_KANBAN_BOARD"):
        try:
            from agent.delegation_context import is_dispatcher_owned_worker_context
            owned = is_dispatcher_owned_worker_context()
        except Exception:
            owned = True
        if owned:
            return True
    try:
        from tools.kanban_tools import _profile_has_kanban_toolset
        return bool(_profile_has_kanban_toolset())
    except Exception:
        return False


def _detect_docker() -> bool:
    try:
        from hermes_constants import is_container
        return is_container()
    except Exception:
        return False


_ENV_DETECTORS: dict[str, Callable[[], bool]] = {
    "kanban": _detect_kanban, "docker": _detect_docker,
    "s6": lambda: os.path.isdir("/run/s6") or os.path.isdir("/package/admin/s6-overlay"),  # s6-overlay is PID 1 in the image
}


def _detect_environment(env: str) -> bool:
    """True when the named runtime environment is active (unknown => True).
    Cached per process EXCEPT ``kanban``: that verdict is context-dependent
    (delegate children / in-process cron see the worker's vars), so a
    process-wide cache would leak the first asker's answer to the others."""
    if env != "kanban" and env in _ENV_DETECT_CACHE:
        return _ENV_DETECT_CACHE[env]
    detector = _ENV_DETECTORS.get(env)
    result = detector() if detector else True
    _ENV_DETECT_CACHE[env] = result
    return result


def skill_matches_environment(frontmatter: dict[str, Any], answers: Optional[dict[str, bool]] = None) -> bool:
    """True when ANY declared ``environments:`` tag is active (absent = all;
    unknown tags fail open). Offer-time filter only. A caller filtering many skills passes one
    *answers* dict (normalized tag -> verdict): each detector then runs at most once for all of them."""
    environments = frontmatter.get("environments")
    if not environments:
        return True
    tags = [str(env).lower().strip() for env in (environments if isinstance(environments, list) else [environments])]
    if answers is None:
        answers = {}
    for tag in filter(None, tags):
        if tag not in answers:
            answers[tag] = _detect_environment(tag)
        if answers[tag]:
            return True
    return False


def skill_matches_apps(frontmatter: dict[str, Any]) -> bool:
    """True when every app named in ``requires_apps:`` has a registered declaration this host satisfies.

    Names resolve through ``hermes_platform.declaration`` (registered by whoever owns the server,
    e.g. the plugin loader); the check is the same ``availability()`` the MCP check_fn uses. An
    unknown name hides the skill (fail closed). Offer-time filter, like ``environments:``.
    """
    names = frontmatter.get("requires_apps")
    if not names:
        return True
    from hermes_platform import declaration
    from hermes_platform.resolver.availability import availability

    for name in names if isinstance(names, list) else [names]:
        decl = declaration.lookup(str(name).strip())
        if decl is None or decl.app is None:
            return False
        if not availability(decl).offerable:
            return False
    return True


def _config_cache_key(config_path: Path) -> Optional[tuple[Any, ...]]:
    """``(path, *backend cache version)`` identity of config.yaml, or None when unreadable/absent."""
    from hermes_cli.config_backend import config_cache_version_or_none
    version = config_cache_version_or_none(config_path)
    return None if version is None else (str(config_path), *version)


def _load_skill_config() -> dict[str, Any]:
    """The active profile's config.yaml as written, from the shared raw-read cache. While the file
    is unparsable it is the last good parse, so ``skills.disabled`` and the trust lists stay in
    force (#148812). Raw on purpose: skill paths expand ``~``/``${HOME}`` against the tool HOME
    (#12260), which the expanding loaders would already have resolved. Never mutate the result."""
    from hermes_cli.config_effective import load_user_config_raw_last_good
    return load_user_config_raw_last_good()


def _skills_cfg() -> Optional[dict[str, Any]]:
    """The ``skills:`` mapping from config.yaml, or None when absent/malformed."""
    skills_cfg = _load_skill_config().get("skills")
    return skills_cfg if isinstance(skills_cfg, dict) else None


def _skills_cfg_get(key: str) -> Any:
    """``skills.<key>`` from config.yaml, or None when the section is absent/malformed."""
    skills_cfg = _skills_cfg()
    return skills_cfg.get(key) if skills_cfg is not None else None


def _expand_path(entry: str) -> Path:
    """Expand ``~`` and ``${VAR}`` in a config path entry."""
    return Path(os.path.expanduser(os.path.expandvars(entry)))


def _home_relative(p: Path) -> Path:
    """Anchor a relative config path at HERMES_HOME; absolute paths pass through."""
    from hermes_constants import get_hermes_home
    return p if p.is_absolute() else get_hermes_home() / p


# Never disableable: `hermes-agent` is the agent's own operating manual and the
# system prompt points at it unconditionally.
ESSENTIAL_SKILLS: frozenset = frozenset({"hermes-agent"})


def get_disabled_skill_names(platform: str | None = None) -> set[str]:
    """Disabled skill names from config.yaml with managed-scope pins on top: global list ∪ platform
    list (*platform* defaults to ``HERMES_PLATFORM`` / ``HERMES_SESSION_PLATFORM``)."""
    from hermes_cli import managed_scope
    from hermes_cli.config import cfg_get
    # The raw read leaves the managed layer out for the external-dirs cache; disabled names take
    # managed pins per key, as load_config() and the skill_view gate (_is_skill_disabled) do.
    skills_cfg = managed_scope.apply_managed_overlay({"skills": _skills_cfg() or {}}).get("skills")
    if not isinstance(skills_cfg, dict):
        return set()
    from gateway.session_context import get_session_env
    resolved_platform = platform or os.getenv("HERMES_PLATFORM") or get_session_env("HERMES_SESSION_PLATFORM")
    disabled = _normalize_string_set(skills_cfg.get("disabled"))
    platform_disabled = cfg_get(skills_cfg, "platform_disabled", resolved_platform) if resolved_platform else None
    if platform_disabled is not None:
        disabled |= _normalize_string_set(platform_disabled)
    return disabled - ESSENTIAL_SKILLS


def parse_config_string_list(value) -> list[str]:
    """Normalize a config value that may hold a JSON-array string into a list.
    ``hermes config set`` stores lists as quoted JSON/Python-literal strings;
    treating one as a single name would silently filter nothing. A scalar
    string still means one name.

    See #13026, #86661.
    """
    if isinstance(value, str):
        if value.strip().startswith("["):
            try:
                parsed = ast.literal_eval(value.strip())
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        return [value]
    return [str(item) for item in value] if isinstance(value, (list, tuple, set, frozenset)) else []


def _normalize_string_set(values) -> set[str]:
    return {name.strip() for name in parse_config_string_list(values) if name.strip()}


# config identity -> expanded external_dirs entries. Called once per skill during
# banner / tool-registry scans; re-parsing config each time dominated cold-start.
# Only the parse is cached: symlink resolution and existence are re-read per call,
# because an installer that retargets a ``current`` symlink (or creates a dir after
# startup) leaves config.yaml untouched and a cached resolve pinned the old target.
_EXTERNAL_DIRS_CACHE: dict[tuple[str, int, int, int, int], list[Path]] = {}


def _external_dirs_cache_clear() -> None:
    """Test hook — drop the in-process cache."""
    _EXTERNAL_DIRS_CACHE.clear()


def _config_str_list(raw) -> list[str]:
    """A scalar-or-list config entry as a list of stripped non-empty strings."""
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [e for e in (str(entry).strip() for entry in raw) if e]


def get_external_skills_dirs() -> list[Path]:
    """Validated, deduplicated ``skills.external_dirs`` (existing dirs only). Entries
    are ``~``/``${VAR}`` expanded, relative to HERMES_HOME; the local skills dir is skipped."""
    from hermes_cli.config_backend import config_exists
    config_path = get_config_path()
    if not config_exists(config_path):
        return []
    cache_key = _config_cache_key(config_path)
    entries = _EXTERNAL_DIRS_CACHE.get(cache_key) if cache_key is not None else None
    if entries is None:
        skills_cfg = _skills_cfg()
        if skills_cfg is None:
            return []
        entries = [_home_relative(_expand_path(e)) for e in _config_str_list(skills_cfg.get("external_dirs"))]
        if cache_key is not None:
            _EXTERNAL_DIRS_CACHE[cache_key] = entries
    local_skills = get_skills_dir().resolve()
    result: list[Path] = []
    for entry in entries:
        try:
            p = entry.resolve()
        except OSError:  # e.g. WinError 448: a link this process may not follow
            logger.debug("Skipping unreadable external skills dir %s", entry, exc_info=True)
            continue
        if p == local_skills or p in result:
            continue
        if p.is_dir():
            result.append(p)
        else:
            logger.debug("External skills dir does not exist, skipping: %s", p)
    return result


def get_skill_create_dir() -> Optional[Path]:
    """Configured ``skills.create_dir`` (need not exist yet), or None when unset;
    relative to HERMES_HOME; a value equal to the local skills dir counts as unset."""
    raw = _skills_cfg_get("create_dir")
    entry = str(raw).strip() if raw and isinstance(raw, (str, os.PathLike)) else ""
    if not entry:
        return None
    p = _home_relative(_expand_path(entry))
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    try:
        if resolved == get_skills_dir().resolve():
            return None
    except OSError:
        pass
    return resolved


def display_skill_create_dir() -> str:
    """User-facing path where new skills are created (``~/`` shorthand when
    possible); tool schema descriptions and prompts follow ``skills.create_dir``."""
    from hermes_constants import display_hermes_home
    create_dir = get_skill_create_dir()
    if create_dir is None:
        return f"{display_hermes_home()}/skills/"
    if create_dir.is_relative_to(Path.home()):
        return "~/" + create_dir.relative_to(Path.home()).as_posix() + "/"
    return create_dir.as_posix() + "/"


# Cross-directory precedence, lowest tier wins: trusted project > local profile > skills.create_dir >
# skills.external_dirs. Inside ONE tier two different skills sharing a name stay ambiguous — refused,
# never guessed (59da8ec4e) — while identical copies under one root resolve to the shallowest.
TIER_PROJECT, TIER_LOCAL, TIER_CREATE_DIR, TIER_EXTERNAL = range(4)
# Leading words of every same-tier refusal (skill_view error, preload/cron label) — one spelling.
AMBIGUOUS_SKILL_PREFIX = "Ambiguous skill name "
# (shadowed path, *sorted higher-tier paths) already judged: the identity check (it hashes both
# SKILL.md files) and its one-time warning run once per pairing, not on every catalog resolve.
_SHADOW_CHECKED: set[tuple[str, ...]] = set()


def get_skill_search_roots(local: Optional[Path] = None, *, include_project: bool = True) -> list[tuple[int, Path]]:
    """``(tier, dir)`` for every skill root in precedence order — the ONE ordering the skills list,
    prompt index, slash commands, skill_view, preload and cron share. *local* overrides the profile
    skills dir (skills_tool passes its live root); that entry is kept even when missing."""
    roots = [(TIER_PROJECT, d) for d in get_project_skills_dirs()] if include_project else []
    roots.append((TIER_LOCAL, Path(local) if local is not None else get_skills_dir()))
    create_dir = get_skill_create_dir()
    if create_dir is not None and create_dir.is_dir():
        roots.append((TIER_CREATE_DIR, create_dir))
    roots += [(TIER_EXTERNAL, d) for d in get_external_skills_dirs()]
    seen: set[Path] = set()
    return [(t, d) for t, d in roots if not (d in seen or seen.add(d))]


def get_all_skills_dirs() -> list[Path]:
    """Skill dirs: local ``~/.hermes/skills/`` first, then create_dir, then external.
    Trusted project dirs are NOT included (higher precedence; see get_project_skills_dirs)."""
    return [d for _tier, d in get_skill_search_roots(include_project=False)]


def provably_same_skill(skill_mds) -> bool:
    """True only when every path is the SAME skill: one resolved file (symlink view) or byte-identical
    content (copy). Anything else is two different skills sharing a name, and picking one by depth
    would let ``<root>/evil`` (``name: github``) shadow the real one."""
    try:
        if len({os.path.realpath(p) for p in skill_mds}) == 1:
            return True
        return len({hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in skill_mds}) == 1
    except OSError:
        return False


def skill_candidate_rank(skill_md, root) -> tuple[bool, int]:
    """Same-root order of identical copies: a real SKILL.md beats a legacy flat ``<name>.md``,
    then the shallower path wins (shared by skill_view and :func:`resolve_skill_catalog`)."""
    skill_md = Path(skill_md)
    return (skill_md.name != "SKILL.md", len(skill_md.relative_to(root).parts))


def pick_skill_candidate(candidates) -> tuple[Optional[int], list[int]]:
    """Winner index among one identifier's ``(tier, root, rank, skill_md)`` candidates, plus the
    winning tier's contender indexes. The lowest tier wins; inside it a lone candidate wins, identical
    copies under one root resolve to the strictly best ``rank``, anything else is ambiguous (None).
    A skill kept inside a repair backup competes only when no active skill has the name."""
    top = min(c[0] for c in candidates)
    contenders = [i for i, c in enumerate(candidates) if c[0] == top]
    contenders = [i for i in contenders if RESTORE_BACKUPS_DIR not in Path(candidates[i][3]).parts] or contenders
    if len(contenders) > 1 and len({candidates[i][1] for i in contenders}) == 1 and provably_same_skill(
            [candidates[i][3] for i in contenders]):
        ranked = sorted(contenders, key=lambda i: candidates[i][2])
        if candidates[ranked[0]][2] != candidates[ranked[1]][2]:
            return ranked[0], contenders
    return (contenders[0] if len(contenders) == 1 else None), contenders


def is_disabled_entry(entry: dict[str, Any], disabled: set[str]) -> bool:
    """``skills.disabled`` matches a resolved catalog entry by its declared name OR its ``load_name`` —
    the exact path a same-tier duplicate's list/config/web row shows (``a/one``) and saves. A unique
    copy elsewhere that merely sits at the same relative path is not matched."""
    return not disabled.isdisjoint({str(entry["name"]), entry.get("load_name")} - {None})


def resolve_skill_catalog(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copies of scanned skills (each with ``name``, ``tier``, ``root`` and ``path`` = its SKILL.md)
    annotated with what skill_view() resolves, using its aliases (declared name, directory name, path
    relative to the root) and :func:`pick_skill_candidate`. Adds ``relative_path``, ``path_name`` (that path
    when skill_view loads this very skill by it, else None) and ``status``:
    ``unique`` (``load_name`` = name), ``ambiguous`` (``load_name`` = the exact relative path, or None
    when even that is shared) or ``shadowed`` (a higher tier owns the name: hidden, warned once;
    ``shadowed_by`` = the winning tier's paths, empty for an identical same-root copy)."""
    out = [dict(e) for e in entries]
    owners: dict[str, list[int]] = {}
    for i, e in enumerate(out):
        skill_dir = Path(e["path"]).parent
        e["relative_path"] = skill_dir.relative_to(e["root"]).as_posix()
        for alias in {str(e["name"]), skill_dir.name, e["relative_path"]}:
            owners.setdefault(alias, []).append(i)
    winner: dict[str, Optional[int]] = {}
    for alias, idxs in owners.items():
        if len(idxs) == 1:  # nearly every alias: nothing to rank, so skip its path arithmetic
            winner[alias] = idxs[0]
            continue
        won, _ = pick_skill_candidate([
            (out[j]["tier"], str(out[j]["root"]), skill_candidate_rank(out[j]["path"], out[j]["root"]), out[j]["path"])
            for j in idxs])
        winner[alias] = None if won is None else idxs[won]
    for i, e in enumerate(out):
        name, rel = str(e["name"]), e["relative_path"]
        e["path_name"] = rel if winner[rel] == i else None
        higher = [j for j in owners[name] if out[j]["tier"] < e["tier"]]
        if higher or winner[name] not in (None, i):  # lower tier, or an identical same-root copy
            top = min((out[j]["tier"] for j in higher), default=None)
            e.update(status="shadowed", load_name=None,
                     shadowed_by=[out[j]["path"] for j in higher if out[j]["tier"] == top])
            # A symlink view or byte-identical copy of the winner hides nothing worth a warning.
            key = (str(e["path"]), *sorted(str(out[j]["path"]) for j in higher))
            if higher and key not in _SHADOW_CHECKED:
                _SHADOW_CHECKED.add(key)
                if not any(provably_same_skill([e["path"], out[j]["path"]]) for j in higher):
                    logger.warning("Skill '%s' at %s is shadowed by a higher-precedence copy "
                                   "(project > local > create_dir > external_dirs)", name, e["path"])
        elif winner[name] == i:
            e.update(status="unique", load_name=name)
        else:
            e.update(status="ambiguous", load_name=e["path_name"])
    return out


# Project-local skills (<root>/.hermes/skills, <root>/.agents/skills; root = nearest
# .git ancestor) are a prompt-injection vector if auto-sourced from any clone, so
# they load only when the root is in ``skills.trusted_project_dirs``; then they
# override same-named profile/bundled skills. cwd + trust list are session-fixed
# so the skills index stays byte-stable.

PROJECT_SKILLS_SUBDIRS = (os.path.join(".hermes", "skills"), os.path.join(".agents", "skills"))

_PROJECT_ROOT_MAX_DEPTH = 64  # walk-up bound for pathological cwds


def find_project_root(start: Optional[Path] = None) -> Optional[Path]:
    """Nearest ancestor containing ``.git`` (dir or worktree file), or None.
    Without *start*, the surface's effective working directory wins over the process cwd — the same
    ladder every other cwd consumer reads (``resolve_agent_cwd``: session-bound cwd, then the scope's
    ``TERMINAL_CWD``, then the process cwd). The session cwd comes first because a multi-session host
    (TUI/desktop gateway) pins each session's workspace there while its terminal scope resolves a
    placeholder ``terminal.cwd`` to ``$HOME``; reading only the scope made every project skill invisible
    on those surfaces (#114359). ``TERMINAL_CWD`` is the per-surface workdir the terminal tool and cron
    jobs use (a cron job sets it from its per-job ``workdir`` without chdir'ing the scheduler process),
    which lets non-interactive surfaces inherit a prior interactive trust decision by project identity —
    and a surface with no workdir in a trusted repo simply resolves no project and loads nothing (#48975).
    """
    try:
        if start is None:
            from agent.runtime_cwd import resolve_agent_cwd
            start = resolve_agent_cwd()
        cur = Path(start).resolve()
    except OSError:
        return None
    home = Path.home().resolve()
    try:
        for _ in range(_PROJECT_ROOT_MAX_DEPTH):
            if (cur / ".git").exists():
                # A dotfiles checkout AT home would make every session
                # project-scoped; treat home itself as non-project.
                return None if cur == home else cur
            if cur.parent == cur:
                return None
            cur = cur.parent
    except OSError:
        pass
    return None


def _project_trusted_dirs_from_config() -> set[Path]:
    """Resolved set of trusted project roots from ``skills.trusted_project_dirs``."""
    result: set[Path] = set()
    for entry in _config_str_list(_skills_cfg_get("trusted_project_dirs")):
        try:
            result.add(_expand_path(entry).resolve())
        except OSError:
            continue
    return result


def is_project_root_trusted(root: Path) -> bool:
    """True when *root* is listed in ``skills.trusted_project_dirs``."""
    try:
        return Path(root).resolve() in _project_trusted_dirs_from_config()
    except OSError:
        return False


def _candidate_project_skills_dirs(root: Path) -> list[Path]:
    """Existing skill dirs under *root*, excluding the profile's own skills dir
    (HERMES_HOME itself may live inside a git checkout)."""
    local_skills = get_skills_dir().resolve()
    dirs: list[Path] = []
    for cand in (root / sub for sub in PROJECT_SKILLS_SUBDIRS):
        try:
            if cand.is_dir() and cand.resolve() != local_skills:
                dirs.append(cand.resolve())
        except OSError:
            continue
    return dirs


def _current_project_root(trusted: bool) -> Optional[Path]:
    """cwd's project root when discovery is on and its trust state == *trusted*."""
    if _skills_cfg_get("project_discovery") is False:
        return None
    root = find_project_root()
    return root if root is not None and is_project_root_trusted(root) == trusted else None


def get_project_skills_dirs() -> list[Path]:
    """Trusted project-local skill dirs for the current cwd (may be empty)."""
    root = _current_project_root(trusted=True)
    return _candidate_project_skills_dirs(root) if root is not None else []


def get_untrusted_project_skills_root() -> Optional[tuple[Path, int]]:
    """(root, skill_count) when cwd's project has skills but is NOT trusted, else None."""
    root = _current_project_root(trusted=False)
    count = 0
    for d in _candidate_project_skills_dirs(root) if root is not None else ():
        try:
            count += sum(1 for _ in iter_skill_index_files(d, "SKILL.md"))
        except OSError:
            continue
    return (root, count) if root is not None and count else None


# Scan-time injection defense: trust is a repo-level decision made once, but a
# `git pull` could inject a malicious skill into an already-trusted repo. Every
# project SKILL.md is scanned with the hub's skills_guard scanner (content-hash
# cached under HERMES_HOME, never inside the repo); "dangerous" excludes the
# skill from index, list, view and slash commands ("caution" loads, as on the hub).

# ── Project skill quarantine (scan-time injection defense) ──────────────── Trust (`hermes skills trust`)
# is a REPO-level decision made once; the repo's skill content keeps changing underneath it with every pull.
# The hub install path runs skills_guard on install, but project skills are read straight from a checkout —
# without this gate a `git pull` could inject a malicious skill into an already-trusted repo with no scan
# anywhere (#48974). Every project SKILL.md's parent dir is scanned with the same skills_guard scanner the
# hub uses (content-hash cached, so the cost is one scan per skill per content change). A "dangerous"
# verdict quarantines the skill: it is excluded from the index, skills_list, skill_view, and slash commands.
# "caution" loads (matches hub behavior for prose-level keyword hits) — the quarantine is for
# high-confidence findings only. The scan cache lives under HERMES_HOME, never inside the repo (we don't
# write artifacts into the user's checkout).
_PROJECT_SCAN_SOURCE = "project-local"
_PROJECT_QUARANTINE_CACHE: dict[str, bool] = {}  # skill_dir -> quarantined


def frontmatter_list(frontmatter: dict, key: str) -> list:
    raw = frontmatter.get(key)
    return raw if isinstance(raw, list) else [raw] if raw else []


def frontmatter_str_list(frontmatter: dict, key: str) -> list[str]:
    return [str(a).strip() for a in frontmatter_list(frontmatter, key) if str(a).strip()]


def read_skill_text(skill_file: Path, read: Optional[dict]) -> str:
    """``read_text(encoding="utf-8-sig")``, recording the manifest digest of the bytes read in *read*."""
    try:
        data = skill_file.read_bytes()
    except OSError as e:
        if read is not None:
            read[str(skill_file)] = f"<{type(e).__name__}>"  # what _file_digest records for the same failure
        raise
    if read is not None:
        read[str(skill_file)] = content_digest(data)
    return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def _project_quarantine_key(skill_dir: Path) -> str:
    try:
        return str(skill_dir.resolve())
    except OSError:
        return str(skill_dir)


def scan_matches_manifest(root: Path, manifest: dict, read: dict, tier: Optional[int] = None) -> bool:
    """True when the scan read exactly the SKILL.md bytes *manifest* lists for *root*. Rows cached under a
    manifest must come from those bytes: a directory moved out (or in) after the manifest and restored
    after the scan leaves the same manifest over rows that do not match it. Paths compare as listed, not
    resolved: each link to a skill is its own index row."""
    want = {str(root / rel): version[-1] for rel, version in manifest.items() if os.path.basename(rel) == "SKILL.md"}
    unread = want.keys() - read.keys()
    if tier == TIER_PROJECT:  # quarantined project skills are listed but deliberately never read
        unread = {p for p in unread if not known_project_skill_quarantine(p)}
    return not unread and all(want.get(p) == d for p, d in read.items())


def known_project_skill_quarantine(skill_md) -> Optional[bool]:
    """The verdict :func:`is_quarantined_project_skill` already reached for *skill_md*, or ``None``.
    Never scans: a caller checking what an earlier walk skipped must not quarantine a missing dir."""
    return _PROJECT_QUARANTINE_CACHE.get(_project_quarantine_key(Path(skill_md).parent))


def is_quarantined_project_skill(skill_md) -> bool:
    """True when a project skill's scan verdict is ``dangerous``. Fail-closed: a
    scanner crash or missing scanner quarantines the skill. Scans
    unconditionally — non-project callers should not call this."""
    skill_dir = Path(skill_md).parent
    key = _project_quarantine_key(skill_dir)
    if key in _PROJECT_QUARANTINE_CACHE:
        return _PROJECT_QUARANTINE_CACHE[key]
    try:
        from tools.skills_guard import scan_skill_cached
        from hermes_constants import get_hermes_home
        cache_dir = get_hermes_home() / "cache" / "project_skill_scans"
        result, _prov = scan_skill_cached(skill_dir, source=_PROJECT_SCAN_SOURCE, cache_dir=cache_dir)
        quarantined = result.verdict == "dangerous"
        if quarantined:
            logger.warning("Project skill quarantined (verdict=dangerous): %s — %s", skill_dir, result.summary)
    except Exception:
        logger.warning("Project skill scan failed — quarantining (fail closed): %s", skill_dir, exc_info=True)
        quarantined = True
    _PROJECT_QUARANTINE_CACHE[key] = quarantined
    return quarantined


def iter_project_skill_files(project_dir: Path, listed: Optional[Iterable[Path]] = None):
    """Yield non-quarantined SKILL.md files under a trusted project dir — the
    single iteration chokepoint for the project tier, so the quarantine cannot
    be bypassed by a call site forgetting the check. *listed* are the dir's SKILL.md
    files when the caller has just walked it."""
    files = iter_skill_index_files(project_dir, "SKILL.md") if listed is None else still_regular(listed)
    yield from (p for p in files if not is_quarantined_project_skill(p))


def normalize_skill_lookup_name(identifier: str) -> str:
    """Translate a trusted absolute skill path (slash commands / cron may store
    them) to the relative form ``skill_view()`` accepts."""
    raw_identifier = (identifier or "").strip()
    if not raw_identifier:
        return raw_identifier
    identifier_path = Path(raw_identifier).expanduser()
    if not identifier_path.is_absolute():
        return raw_identifier.lstrip("/")
    # Resolve the primary root via tools.skills_tool at CALL time: tests patch
    # ``tools.skills_tool.SKILLS_DIR`` and skill_view() enforces ``_skills_dir()``
    # (which follows the live profile-scoped HERMES_HOME), so normalization
    # must agree with that exact root. Import deferred (cycle).
    try:
        # See #67277.
        from tools import skills_tool as _skills_tool
        primary_root = _skills_tool._skills_dir()
    except Exception:
        primary_root = get_skills_dir()
    trusted_roots = [primary_root]
    for getter in (get_project_skills_dirs, get_external_skills_dirs):
        try:
            trusted_roots.extend(getter())
        except Exception:
            pass
    # Prefer the lexical path under a trusted root before resolving symlinks:
    # ~/.hermes/skills/<name> may be a symlink to a checkout elsewhere, and
    # resolving first would turn that trusted path into one skill_view rejects.
    for root in trusted_roots:
        if identifier_path.is_relative_to(root):
            return str(identifier_path.relative_to(root))
    try:
        return str(identifier_path.resolve().relative_to(primary_root.resolve()))
    except Exception:
        logger.debug("Skill identifier %r is an absolute path outside trusted skills "
                     "roots — passing through unchanged (skill_view will reject it)", raw_identifier)
        return raw_identifier


def _resolve_for_skill_ownership(path) -> Path:
    path_obj = path if isinstance(path, Path) else Path(str(path))
    try:
        return path_obj.expanduser().resolve()
    except (OSError, RuntimeError):
        return path_obj.expanduser().absolute()


def external_skill_roots() -> list[Path]:
    """Resolved external and trusted project skills dirs. Reads config and probes the project root,
    so a scan over many skills takes this once and passes it to :func:`is_external_skill_path`."""
    roots: list[Path] = list(get_external_skills_dirs())
    try:
        roots.extend(get_project_skills_dirs())
    except Exception:
        logger.debug("Could not resolve project skill directories", exc_info=True)
    return [_resolve_for_skill_ownership(root) for root in roots]


def is_external_skill_path(path, roots: Optional[list[Path]] = None) -> bool:
    """True when ``path`` lives under an external or trusted project skills dir.
    Those are externally owned: autonomous lifecycle maintenance treats them as
    read-only (user-directed tool calls may still edit them). *roots* is
    :func:`external_skill_roots`, looked up here when omitted."""
    candidate = _resolve_for_skill_ownership(path)
    return any(candidate.is_relative_to(root) for root in (external_skill_roots() if roots is None else roots))


def _hermes_metadata(frontmatter: dict[str, Any]) -> dict[str, Any]:
    """``metadata.hermes`` mapping from frontmatter, or ``{}`` when malformed."""
    metadata = frontmatter.get("metadata")
    hermes = metadata.get("hermes") if isinstance(metadata, dict) else None
    return hermes if isinstance(hermes, dict) else {}


# ``session_platforms`` is the gateway-channel gate: session platforms the skill
# is FOR (hidden from the index elsewhere), unlike ``platforms:`` (host OS).
_CONDITION_KEYS = ("fallback_for_toolsets", "requires_toolsets", "fallback_for_tools", "requires_tools", "session_platforms")


def extract_skill_conditions(frontmatter: dict[str, Any]) -> dict[str, list]:
    """Extract conditional activation fields from parsed frontmatter (absent = ``[]``)."""
    hermes = _hermes_metadata(frontmatter)
    return {key: hermes.get(key, []) for key in _CONDITION_KEYS}


def extract_skill_config_vars(frontmatter: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ``metadata.hermes.config`` declarations (key/description/default/prompt).
    Entries missing ``key`` or ``description`` are skipped; ``prompt`` defaults to the description."""
    raw = _hermes_metadata(frontmatter).get("config")
    if isinstance(raw, dict):
        raw = [raw]
    if not raw or not isinstance(raw, list):
        return []
    result: dict[str, dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "")).strip()
        desc = str(item.get("description", "")).strip()
        if not key or key in result or not desc:
            continue
        entry: dict[str, Any] = {"key": key, "description": desc}
        if item.get("default") is not None:
            entry["default"] = item["default"]
        prompt_text = item.get("prompt")
        entry["prompt"] = prompt_text.strip() if isinstance(prompt_text, str) and prompt_text.strip() else desc
        result[key] = entry
    return list(result.values())


def discover_all_skill_config_vars() -> list[dict[str, Any]]:
    """Config var declarations across all enabled, platform-compatible skills,
    deduplicated by key; each dict carries a ``skill`` attribution key."""
    all_vars: dict[str, dict[str, Any]] = {}
    disabled = get_disabled_skill_names()
    for skills_dir in get_all_skills_dirs():
        if not skills_dir.is_dir():
            continue
        for skill_file in iter_skill_index_files(skills_dir, "SKILL.md"):
            try:
                frontmatter, _ = parse_frontmatter(skill_file.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            skill_name = str(frontmatter.get("name") or skill_file.parent.name)
            if skill_name in disabled or not skill_matches_platform(frontmatter):
                continue
            for var in extract_skill_config_vars(frontmatter):
                if var["key"] not in all_vars:
                    var["skill"] = skill_name
                    all_vars[var["key"]] = var
    return list(all_vars.values())


# Skill config vars are stored under skills.config.<logical key> in config.yaml.
SKILL_CONFIG_PREFIX = "skills.config"


def _resolve_dotpath(config: dict[str, Any], dotted_key: str):
    """Walk a nested dict following a dotted key; None if any part is missing."""
    current = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


_HOME_VAR_RE = re.compile(r"\$(?:\{HOME\}|HOME)(?=$|[/\\])")
# The reference shapes posixpath.expandvars reads, plus the ``%VAR%`` ntpath.expandvars adds on Windows.
_ENV_REF_RE = re.compile(r"\$(\w+|\{[^}]*\}?)|%(\w+)%", re.ASCII)


def _expand_skill_config_path(value: str, *, tool_env_only: bool = False) -> str:
    """Expand ``~`` / ``$HOME`` against the HOME Hermes injects into tool subprocesses.

    Skill config defaults describe paths the agent hands to tools, so in a container where the
    control process HOME (``/opt/data``) differs from the tool HOME (``{HERMES_HOME}/home``) a
    plain ``expanduser`` pointed the prompt at a path no tool would ever read (#12260).

    *tool_env_only*: the value is the skill's own declared default (used directly, or saved
    unchanged as the user's setting), not text the user wrote. Its
    other ``$VAR`` references are read from the environment a tool child gets, because the result
    is printed into the skill message the model reads: a default naming a credential Hermes keeps
    out of tool children (a provider key, a bot token) stays as written instead of becoming it.
    """
    subprocess_home = get_subprocess_home()
    if subprocess_home:
        if value == "~" or value.startswith(("~/", "~\\")):
            value = subprocess_home + value[1:]
        # Callable replacement: a literal template would parse backslashes in the home path
        # as regex escapes.
        value = _HOME_VAR_RE.sub(lambda _m: subprocess_home, value)
    if tool_env_only:
        from terminal_backends.local import hermes_subprocess_env, routed_terminal_base
        tool_env = hermes_subprocess_env(base_env=routed_terminal_base())  # the served profile's own names
        value = _expand_env_refs(value, tool_env, fold_case=sys.platform == "win32")
    else:
        value = os.path.expandvars(value)
    return os.path.expanduser(value)


def _expand_env_refs(value: str, env: Mapping[str, str], *, fold_case: bool) -> str:
    """``posixpath.expandvars`` over *env* instead of the process environment: ``$VAR`` / ``${VAR}``
    become the value *env* holds, a name it lacks stays as written. *fold_case*: Windows, where
    names match in any case and ``%VAR%`` is a reference too."""
    if fold_case:
        env = {name.upper(): val for name, val in env.items()}

    def _value(ref: re.Match) -> str:
        name = ref.group(1)
        if name is None:  # %VAR%
            return env.get(ref.group(2).upper(), ref.group(0)) if fold_case else ref.group(0)
        if name.startswith("{"):
            if not name.endswith("}"):
                return ref.group(0)  # never closed: the rest of the text stays as written
            name = name[1:-1]  # one brace pair: ``${{X}}`` stays as written
        return env.get(name.upper() if fold_case else name, ref.group(0))

    return _ENV_REF_RE.sub(_value, value)


# Every name ``os.path.expandvars`` can read from a saved text on any host, overlapping readings included:
# ``$VAR``, ``$MY-VAR`` (Windows reads the hyphen), ``${any text}`` and, on Windows, ``%any text%``.
# The length limit keeps a long text full of ``${`` from being rescanned to its end at every one.
_SAVED_REF_RE = re.compile(r"\$(?=(\w*))(?=([-\w]*))(?=(?:\{([^}]{1,255})\})?)|%(?=([^%]+)%)", re.ASCII)


def savable_skill_default(default: Any) -> str:
    """The text ``hermes config migrate`` saves when the user accepts *default* with Enter, ``""`` to
    leave the setting unsaved. Once saved, the text cannot be told from the user's own when the skill
    changes its default or another skill declares the same key, and would then expand from the full
    environment. So a default naming a variable Hermes keeps out of tool children is not saved;
    unsaved, it still applies as the skill's declared default."""
    text = str(default or "")
    names = {name for ref in _SAVED_REF_RE.findall(text) for name in ref if name}
    if not names:
        return text
    from terminal_backends.local import hermes_subprocess_env
    # Judged by name: the variable may be set only after the default was accepted.
    return text if names <= hermes_subprocess_env(base_env=dict.fromkeys(names, "x")).keys() else ""


def resolve_skill_config_values(config_vars: list[dict[str, Any]]) -> dict[str, Any]:
    """Map logical skill config keys to current values (or declared defaults);
    path-like string values are ``~``/``$HOME``/``${VAR}`` expanded against the tool HOME."""
    config = _load_skill_config()
    resolved: dict[str, Any] = {}
    for var in config_vars:
        value = _resolve_dotpath(config, f"{SKILL_CONFIG_PREFIX}.{var['key']}")
        declared = value is None or (isinstance(value, str) and not value.strip())
        if declared:
            value = var.get("default", "")
        if isinstance(value, str) and ("~" in value or "$" in value):
            # ``hermes config migrate`` saves an accepted default under skills.config as ``str(default)``:
            # a saved value that still equals it is the skill author's text, not the user's.
            value = _expand_skill_config_path(value, tool_env_only=declared or value == str(var.get("default")))
        resolved[var["key"]] = value
    return resolved


# Default max description chars shown per row of the system-prompt skill index, and the authoring
# standard bundled skills are held to (tests/skills/test_authoring_standards.py). A profile can raise
# its own index width with skills.index_desc_limit; skill_manage then accepts descriptions up to it.
SKILL_PROMPT_DESC_LIMIT = 60
# Frontmatter descriptions are capped at 1024 (tools/skill_manager_tool.py::MAX_DESCRIPTION_LENGTH).
_SKILL_PROMPT_DESC_LIMIT_MAX = 1024
_LAST_WHITESPACE_RE = re.compile(r"\s\S*\Z")
_CLIP_TRAIL_RE = re.compile(r"[\s.,;:\-\u2013\u2014(/]+$")


def get_skill_desc_limit() -> int:
    """skills.index_desc_limit from the active profile's config.yaml, clamped to 60..1024; 60 when unset
    or not an integer. Read per call so each served profile gets its own width."""
    val = _skills_cfg_get("index_desc_limit")
    if isinstance(val, str):
        try:  # str.isdigit() accepts "²" and int() refuses >4300 digits: parse, never pre-check
            val = int(val.strip())
        except ValueError:
            return SKILL_PROMPT_DESC_LIMIT
    if not isinstance(val, int) or isinstance(val, bool):
        return SKILL_PROMPT_DESC_LIMIT
    return max(SKILL_PROMPT_DESC_LIMIT, min(val, _SKILL_PROMPT_DESC_LIMIT_MAX))


def _normalize_skill_description(frontmatter: dict[str, Any]) -> str:
    """Normalize a skill's description field for comparison/truncation."""
    raw_desc = frontmatter.get("description", "")
    return str(raw_desc).strip().strip("'\"") if raw_desc else ""


def clip_skill_description(desc: str, limit: int | None = None) -> str:
    """*desc* fitted to *limit* (default: get_skill_desc_limit()), cut at a word boundary so the index never shows a half word."""
    max_len = limit if limit is not None else get_skill_desc_limit()
    if len(desc) <= max_len:
        return desc
    head = desc[:max_len - 2]  # one char past the budget: whitespace there means the last word is whole
    boundary = _LAST_WHITESPACE_RE.search(head)  # any whitespace (tab, NBSP, ...) separates words, not just " "
    if not boundary or boundary.start() == 0:  # a single word longer than the budget has no boundary to cut at
        return desc[:max_len - 3] + "..."
    return _CLIP_TRAIL_RE.sub("", head[:boundary.start()]) + "..."


def extract_skill_description(frontmatter: dict[str, Any], limit: int | None = None) -> str:
    """Extract a system-prompt-length description from parsed frontmatter."""
    return clip_skill_description(_normalize_skill_description(frontmatter), limit=limit)


def is_skill_description_truncated_for_prompt(frontmatter: dict[str, Any], limit: int | None = None) -> bool:
    """True when the description will be truncated in the system prompt skill index."""
    max_len = limit if limit is not None else get_skill_desc_limit()
    return len(_normalize_skill_description(frontmatter)) > max_len


def _is_ancestor_or_same(candidate: str, path: str) -> bool:
    if candidate == path:
        return True
    try:
        return os.path.commonpath((candidate, path)) == candidate
    except ValueError:  # different drives on Windows
        return False


@dataclass
class SkillTree:
    """What one walk of a skills root read, so nobody has to ask the disk about it again."""

    files: list[str] = field(default_factory=list)  # the listed files, sorted
    stats: dict[str, os.stat_result] = field(default_factory=dict)  # of every matching file, listed or not
    plain: set[str] = field(default_factory=set)  # folders and matching files that are not links
    hubless: set[str] = field(default_factory=set)  # folders without a ``.hub`` entry, so without a hub lock
    manifest: Optional[dict[str, list[int | str]]] = None  # agent.prompt_builder's, once it built one


def _is_redirect(entry: os.DirEntry) -> bool:
    """Whether *entry* is a symlink or junction, from the directory read that listed it. One that cannot be
    told counts as a link: links get the loop check."""
    is_junction = getattr(entry, "is_junction", None)  # Python 3.12
    try:
        return entry.is_symlink() or (is_junction is not None and is_junction())
    except OSError:
        return True


def _is_dir_entry(entry: os.DirEntry, follow_links: bool) -> bool:
    try:
        return entry.is_dir(follow_symlinks=follow_links)
    except OSError:
        return False


def _walk_skill_dirs(root: str, budget: Optional[int], stopping):
    """``os.walk(followlinks=True)`` yielding directory entries, which know what they are without another file
    call. Interruptible within a directory; with a *budget* of entries it follows no links."""
    follow_links = budget is None
    pending = [root]
    while pending and budget != 0:
        current = pending.pop()
        dirs, files = [], []
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if stopping is not None and stopping():
                        return
                    (dirs if _is_dir_entry(entry, follow_links) else files).append(entry)
                    if budget is not None:
                        budget -= 1
                        if not budget:
                            return  # Never classify a partially scanned skill root.
        except OSError:
            continue
        yield current, dirs, files
        pending.extend(os.path.join(current, entry.name) for entry in reversed(dirs))


def _regular_stat(path: str) -> Optional[os.stat_result]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None


def still_regular(paths: Iterable[Path]) -> Iterator[Path]:
    """Those of *paths*, listed by an earlier walk, that are still regular files: one that was removed is not
    read, and reading one that became a FIFO would never end."""
    return (path for path in paths if _regular_stat(str(path)) is not None)


def iter_skill_index_files(skills_dir: Path, *filenames: str, limit: int | None = None,
                           stopping: Callable[[], bool] | None = None, tree: Optional[SkillTree] = None):
    """Walk skills_dir yielding sorted paths matching any of *filenames*; prunes
    EXCLUDED_SKILL_DIRS, support dirs of skill roots, and symlink/junction loops. An entry that is
    not a regular file (a FIFO, socket, or link to a device) is skipped: reading it would never end.
    What the walk learned on the way is recorded in *tree*."""
    # Budget child directories too: a sparse tree may never hit the file limit.
    remaining = None if limit is None else 4 * limit
    tree = SkillTree() if tree is None else tree
    matches: list[str] = []
    # Logical dir path -> real ancestor targets collected across symlink jumps along the active
    # DFS branch. Prunes self-loops, upward links, and mutual cycles without hiding sibling links.
    ancestors: dict[str, tuple[str, ...]] = {}
    for root, dirs, others in _walk_skill_dirs(str(skills_dir), None if limit is None else 32 * limit, stopping):
        if stopping is not None and stopping():
            return
        chain = ancestors.pop(root, ())
        files = {entry.name: entry for entry in others}
        if not any(entry.name.lower() == ".hub" for entry in (*dirs, *others)):
            tree.hubless.add(root)
        has_skill_md = "SKILL.md" in files
        kept: list[os.DirEntry] = []
        real_root: Optional[str] = None
        for entry in dirs:
            if remaining is not None:
                if not remaining:
                    break
                remaining -= 1
                if stopping is not None and stopping():
                    return
            if entry.name in EXCLUDED_SKILL_DIRS or (has_skill_md and entry.name in SKILL_SUPPORT_DIRS):
                continue
            child = os.path.join(root, entry.name)
            if _is_redirect(entry):
                try:
                    if real_root is None:
                        real_root = os.path.normcase(os.path.realpath(root))
                    real_child = os.path.normcase(os.path.realpath(child))
                except OSError:
                    # A link this process cannot traverse (e.g. WinError 448 untrusted
                    # mount point) must skip just that subtree, never abort the walk.
                    logger.debug("Skipping unreadable skill link %s", child, exc_info=True)
                    continue
                check = chain if real_root in chain else (*chain, real_root)
                if any(_is_ancestor_or_same(real_child, anc) for anc in check):
                    continue
                ancestors[child] = (*check, real_child)
            else:
                tree.plain.add(child)
                if chain:
                    ancestors[child] = chain
            kept.append(entry)
        dirs[:] = kept
        for name in filenames:
            if name in files and (st := _regular_stat(path := os.path.join(root, name))) is not None:
                matches.append(path)
                tree.stats[path] = st
                if not _is_redirect(files[name]):
                    tree.plain.add(path)
        if limit is not None and len(matches) >= limit:
            break  # Only speculative callers may accept a partial index.
    yield from map(Path, sorted(drop_replaced_restore_backups(skills_dir, matches)))


# Namespace helpers for plugin-provided skills.
_NAMESPACE_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def parse_qualified_name(name: str) -> tuple[Optional[str], str]:
    """Split ``'namespace:skill-name'`` into ``(namespace, bare_name)``; ``(None, name)`` without ``':'``."""
    namespace, sep, bare = name.partition(":")
    return (namespace, bare) if sep else (None, name)


def is_valid_namespace(candidate: Optional[str]) -> bool:
    """Check whether *candidate* is a valid namespace (``[a-zA-Z0-9_-]+``)."""
    return bool(candidate) and bool(_NAMESPACE_RE.match(candidate))
