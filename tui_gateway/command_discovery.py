"""Shared slash discovery data; no server import or session execution runtime.

Transport wrappers own authentication and profile binding before calling these
builders. Keep the legacy catalog and completion semantics identical here.
"""
import contextlib
from dataclasses import dataclass
from importlib import import_module
import logging
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_TUI_HIDDEN: frozenset[str] = frozenset({"sethome", "set-home", "approve", "deny"})

_TUI_EXTRA: list[tuple[str, str, str]] = [
    ("/logs", "Show recent gateway log lines", "TUI"),
    ("/mouse", "Set mouse tracking preset [on|off|toggle|wheel|buttons|all]", "TUI"),
]

_SLASH_EXTRAS = [
    ("/logs", "Show recent gateway log lines"),
    ("/mouse", "Set mouse tracking preset [on|off|toggle|wheel|buttons|all]")]


def _item(text: str, meta: str, display: str | None = None) -> dict:
    return {"text": text, "display": display if display is not None else text, "meta": meta}


def _skill_usage_lookup():
    """``(usage, origin)`` callables for the skill catalog: activity count (use + view + patch) and
    "hub" / "bundled" / "local" (``/api/skills`` ``provenance``, "local" spelled "agent"). Failure → 0 / "local"."""
    try:
        from tools.skill_usage import (
            _read_bundled_names, _read_hub_installed_names, activity_count, load_usage)
        records, bundled, hub = load_usage(), _read_bundled_names(), _read_hub_installed_names()
    except Exception as e:
        logger.debug("skill usage lookup unavailable: %s", e)
        return (lambda _name: 0), (lambda _name: "local")

    def usage(name: str) -> int:
        with contextlib.suppress(Exception):
            return activity_count(records.get(name) or {})
        return 0

    def origin(name: str) -> str:
        return "hub" if name in hub else "bundled" if name in bundled else "local"
    return usage, origin


_SLASH_COMPLETION_LIMIT = 30


def _rank_slash_completions(items: list[dict], usage, origin_of, *, browsing: bool, score_of=None,
                            registry_command_names: frozenset[str] | None = None) -> list[dict]:
    """Registry commands keep their order; only skills reorder: fuzzy ``score_of`` first, then most-used, then
    A-Z. The limit is spent PER KIND (a flat cut on a large install offered no skill at all). ``browsing``
    (bare ``/``) drops never-used bundled skills as noise; a typed query is SEARCHING — nothing pruned, only reordered.
    While browsing, only names in ``registry_command_names`` (default ``GATEWAY_KNOWN_COMMANDS``) skip the cap:
    plugin-registered commands are also ``kind != "skill"`` but unbounded, so they stay capped like skills."""
    def name_of(item: dict) -> str:
        return str(item.get("text", "")).strip().lstrip("/").lower()
    commands = [item for item in items if item.get("kind") != "skill"]
    skills = [item for item in items if item.get("kind") == "skill"]
    if browsing:
        skills = [item for item in skills if origin_of(name_of(item)) != "bundled" or usage(name_of(item)) > 0]
    skills.sort(key=lambda item: (
        *(() if score_of is None else (score_of(item),)), -usage(name_of(item)), name_of(item)))
    if browsing:
        if registry_command_names is None:
            from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS
            registry_command_names = GATEWAY_KNOWN_COMMANDS
        fixed = [c for c in commands if name_of(c) in registry_command_names]
        other = [c for c in commands if name_of(c) not in registry_command_names]
        ranked_commands = fixed + other[:_SLASH_COMPLETION_LIMIT]
    else:
        ranked_commands = commands[:_SLASH_COMPLETION_LIMIT]
    return ranked_commands + skills[:_SLASH_COMPLETION_LIMIT]


_DETAILS_SECTIONS = ("thinking", "tools", "subagents", "activity")
_DETAILS_MODES = ("hidden", "collapsed", "expanded")


def _details_root_meta(candidate: str) -> str:
    if candidate in _DETAILS_SECTIONS:
        return "section override"
    return "cycle global mode" if candidate == "cycle" else "global mode"


def _details_completions(text: str, command: str = "/verbose details") -> list[dict] | None:
    """Argument completions for ``/verbose details [section] [mode]``; None when ``text`` is not that command."""
    if not text.lower().startswith(command):
        return None
    head = text[len(command):]
    if head and not head.startswith(" "):
        return None
    body = head.removeprefix(" ")
    parts = body.split()
    trailing = text.endswith(" ")
    root_candidates = (*_DETAILS_MODES, "cycle", *_DETAILS_SECTIONS)
    if not body or (not parts and trailing):
        lead = "" if trailing else " "
        return [_item(f"{lead}{c}", _details_root_meta(c)) for c in root_candidates]
    if len(parts) == 1 and not trailing:
        prefix = parts[0].lower()
        return [_item(c, _details_root_meta(c)) for c in root_candidates if c.startswith(prefix) and c != prefix]
    section = parts[0].lower() if parts else ""
    if section not in _DETAILS_SECTIONS:
        return []

    def section_meta(candidate: str) -> str:
        return f"clear {section} override" if candidate == "reset" else f"set {section}"
    mode_candidates = (*_DETAILS_MODES, "reset")
    if len(parts) == 1:  # trailing space after the section
        return [_item(c, section_meta(c)) for c in mode_candidates]
    if len(parts) == 2 and not trailing:
        prefix = parts[1].lower()
        return [_item(c, section_meta(c)) for c in mode_candidates if c.startswith(prefix) and c != prefix]
    return []


# `/verbose` modes only the TUI runs (Ink's /details and /density); the registry's subcommands are the CLI's too.
_TUI_VERBOSE_MODES = (("details", "Control agent detail visibility"), ("density", "Toggle compact display mode"))


def _tui_verbose_mode_completions(text: str) -> list[dict]:
    """``/verbose <partial>`` completions for the TUI-only modes (empty for any other text)."""
    head, sep, partial = text.partition(" ")
    if head.lower() != "/verbose" or not sep or " " in partial:
        return []
    word = partial.lower()
    return [{**_item(name, meta), "kind": "command"} for name, meta in _TUI_VERBOSE_MODES
            if name.startswith(word) and name != word]


class _Catalog:
    """Accumulator for commands.catalog: ``pairs`` (every [key, desc]), ``canon`` (lowercase
    key/alias → canonical key), ``commands`` (key → desktop meta) and ordered categories."""

    def __init__(self) -> None:
        self.pairs: list[list[str]] = []
        self.canon: dict[str, str] = {}
        self.commands: dict[str, dict[str, str | None]] = {}
        self.cat_map: dict[str, list[list[str]]] = {}  # insertion order = category order
        self.plugin_commands: dict[str, str] = {}  # every plugin command, also those a display row hides
        self.plugin_busy_commands: list[str] = []
        self.plugin_subcommands: dict[str, list[str]] = {}

    def add(self, key: str, desc: str, cat: str) -> None:
        self.canon[key.lower()] = key
        self.pairs.append([key, desc])
        self.cat_map.setdefault(cat, []).append([key, desc])


def _catalog_registry(cat: _Catalog, module_loader) -> None:
    commands = module_loader("hermes_cli.commands")
    verdict = module_loader("gateway.session_commands").command_verdict
    for cmd in commands.COMMAND_REGISTRY:
        # ``slash_exec``: the shared gateway's slash.exec runs the bare command for a local session. A
        # client offers a registry command only when it runs it itself or this is true (Ink: completion).
        meta = {**commands.command_desktop_meta(cmd), "slash_exec": verdict(cmd.name) != "refused"}
        cat.commands.update({f"/{key}": dict(meta) for key in (cmd.name, *cmd.aliases)})
        if cmd.name in _TUI_HIDDEN or cmd.gateway_only:
            continue
        cat.add(f"/{cmd.name}", commands._build_description(cmd), cmd.category)
        for a in cmd.aliases:
            cat.canon[f"/{a}".lower()] = f"/{cmd.name}"
    for name, desc, category in _TUI_EXTRA:
        # Registry command/alias wins over a colliding TUI extra (e.g. /compact).
        if name.lower() not in cat.canon:
            cat.add(name, desc, category)


def _catalog_quick_commands(cat: _Catalog, load_cfg) -> None:
    qcmds = load_cfg().get("quick_commands", {}) or {}
    if not (isinstance(qcmds, dict) and qcmds):
        return
    cat.cat_map.setdefault("User commands", [])  # category exists even when every entry is malformed
    for qname, qc in sorted(qcmds.items()):
        if not isinstance(qc, dict):
            continue
        qtype = qc.get("type", "")
        default_desc = {"exec": f"exec: {qc.get('command', '')}", "alias": f"alias → {qc.get('target', '')}"}
        desc = str(qc.get("description") or default_desc.get(qtype, qtype or "quick command"))
        cat.add(f"/{qname}", desc, "User commands")


def _catalog_plugin_commands(cat: _Catalog, module_loader) -> None:
    from hermes_cli.plugins_context import infer_plugin_argument_mode, normalize_plugin_subcommands

    plugin_cmds = module_loader("hermes_cli.plugins").get_plugin_commands() or {}
    if plugin_cmds:
        cat.cat_map.setdefault("Plugin commands", [])
    for pname, info in sorted(plugin_cmds.items()):
        key = f"/{pname}"
        if not isinstance(info, dict):
            continue
        cat.plugin_commands[pname] = str(info.get("description") or "Plugin command")
        if info.get("busy_policy") == "dispatch":  # register_command: a client runs it mid-turn
            cat.plugin_busy_commands.append(pname)
        if key.lower() in cat.canon:
            continue
        cat.add(key, cat.plugin_commands[pname], "Plugin commands")
        norm_subs = normalize_plugin_subcommands(info.get("subcommands"))
        if norm_subs:
            cat.plugin_subcommands[key] = [sub_name for sub_name, _ in norm_subs]
        mode = infer_plugin_argument_mode(
            info.get("argument_mode"),
            subcommands=norm_subs,
            args_hint=str(info.get("args_hint") or ""),
        )
        cat.commands[key] = {"argument_mode": mode, "desktop": None}


def _catalog_skills(cat: _Catalog, skills: dict[str, dict], module_loader) -> str:
    """Append skill pairs and fill ``skills`` = ``{key: {usage, origin}}`` (every consumer ranks by them).
    Returns the one-line notice for skills whose name is a built-in command (no ``/<name>`` entry;
    ``agent.skill_commands`` guard), ``""`` when none."""
    usage, origin_of = _skill_usage_lookup()
    sc = module_loader("agent.skill_commands")
    for k, info in sorted(sc.get_interactive_skill_commands().items()):
        cat.pairs.append([k, str(info.get("description", "Skill"))])
        name = str(info.get("name") or k.lstrip("/"))
        skills[k] = {"usage": usage(name), "origin": origin_of(name)}
    collision_note = getattr(sc, "skill_command_collision_note", None)
    if collision_note is None:
        return ""
    names = sorted(s["name"] for s in module_loader("tools.skills_tool").find_all_skills())
    return "; ".join(filter(None, map(collision_note, names)))


_CATALOG_REVALIDATE_FLOOR_S = 2.0
_MAX_CATALOG_SCOPES = 64
_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[tuple, "_CatalogCacheEntry"] = {}
_CATALOG_INFLIGHT: set[tuple] = set()
_skills_changed_epoch = 0
_catalog_cache_gen = 0
_catalog_build_seq = 0  # orders every build (sync or background) so an older one never overwrites a newer


@dataclass(frozen=True)
class _CatalogCacheEntry:
    payload: dict
    plugin_tag: tuple | None
    config_stamp: tuple
    skill_sig: Any
    reload_gen: int
    skills_epoch: int
    built_at: float
    degraded: bool = False
    build_seq: int = 0


@dataclass(frozen=True)
class _CatalogScopeState:
    scope_key: tuple | None
    plugin_tag: tuple | None
    config_stamp: tuple
    skill_sig: Any
    reload_gen: int
    skills_epoch: int


def note_skills_changed() -> None:
    """Bump the skill-change epoch when the change watcher observes a disk move."""
    global _skills_changed_epoch
    with _CATALOG_LOCK:
        _skills_changed_epoch += 1


def clear_command_catalog_cache() -> None:
    """Drop cached command catalogs (test isolation)."""
    global _catalog_cache_gen
    with _CATALOG_LOCK:
        _CATALOG_CACHE.clear()
        _catalog_cache_gen += 1


def _stat_stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def _plugin_registration_tag(plugins_mod) -> tuple | None:
    """In-memory tag of the active home's plugin registrations (zero discovery I/O)."""
    get_mgr = getattr(plugins_mod, "get_plugin_manager", None)
    if get_mgr is None:
        return None
    try:
        from hermes_cli.plugins_context import normalize_plugin_subcommands
        mgr = get_mgr()
        cmd_sig = tuple(
            (
                k,
                str(v.get("description") or ""),
                v.get("busy_policy"),
                v.get("argument_mode"),
                v.get("args_hint"),
                normalize_plugin_subcommands(v.get("subcommands")),
            )
            for k, v in sorted((getattr(mgr, "_plugin_commands", None) or {}).items())
            if isinstance(v, dict)
        )
        skill_sig = tuple(str(m.get("name") or "") for m in mgr.list_plugin_skill_metadata())
        return (bool(getattr(mgr, "_discovered", False)), cmd_sig, skill_sig)
    except Exception:  # health: allow BLE001 -- degraded plugin manager falls back to uncached build
        return None


def _catalog_scope_state(load_cfg, module_loader) -> _CatalogScopeState:
    from agent.skill_commands import (
        _resolve_skill_commands_home,
        _resolve_skill_commands_platform,
        _resolve_skill_commands_project,
        published_skill_signature,
        skill_commands_reload_generation,
    )
    platform = _resolve_skill_commands_platform()
    home = _resolve_skill_commands_home()
    project = _resolve_skill_commands_project()
    skill_key = (platform, home, project)
    plugins_mod = None
    with contextlib.suppress(Exception):
        plugins_mod = module_loader("hermes_cli.plugins")
    sc_mod = None
    with contextlib.suppress(Exception):
        sc_mod = module_loader("agent.skill_commands")
    candidate = (
        platform, home, project, load_cfg, module_loader,
        getattr(plugins_mod, "get_plugin_commands", None),
        getattr(sc_mod, "get_interactive_skill_commands", None),
    )
    try:
        hash(candidate)
        scope_key: tuple | None = candidate
    except TypeError:
        scope_key = None
    home_path = Path(home) if home else None
    config_stamp = (
        (_stat_stamp(home_path / "config.yaml"), _stat_stamp(home_path / "skills" / ".usage.json"))
        if home_path is not None else (None, None)
    )
    with _CATALOG_LOCK:
        skills_epoch = _skills_changed_epoch
    return _CatalogScopeState(
        scope_key=scope_key,
        plugin_tag=_plugin_registration_tag(plugins_mod),
        config_stamp=config_stamp,
        skill_sig=published_skill_signature(skill_key),
        reload_gen=skill_commands_reload_generation(),
        skills_epoch=skills_epoch,
    )


def _copy_command_meta(meta: dict) -> dict:
    return {k: list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v for k, v in meta.items()}


def _copy_catalog(payload: dict) -> dict:
    return {
        "pairs": [row[:] for row in payload["pairs"]],
        "sub": {k: v[:] for k, v in payload["sub"].items()},
        "canon": dict(payload["canon"]),
        "commands": {k: _copy_command_meta(v) for k, v in payload["commands"].items()},
        "categories": [{"name": c["name"], "pairs": [row[:] for row in c["pairs"]]} for c in payload["categories"]],
        "skills": {k: dict(v) for k, v in payload["skills"].items()},
        "skill_count": payload["skill_count"],
        "warning": payload["warning"],
        "plugin_discovery_error": payload["plugin_discovery_error"],
        "plugin_commands": dict(payload["plugin_commands"]),
        "plugin_busy_commands": list(payload["plugin_busy_commands"]),
        "retired": dict(payload["retired"]),
    }


def _lookup_catalog_entry(scope_key: tuple) -> _CatalogCacheEntry | None:
    with _CATALOG_LOCK:
        entry = _CATALOG_CACHE.get(scope_key)
        if entry is not None:
            _CATALOG_CACHE.pop(scope_key, None)
            _CATALOG_CACHE[scope_key] = entry
        return entry


def _next_build_seq() -> int:
    global _catalog_build_seq
    with _CATALOG_LOCK:
        _catalog_build_seq += 1
        return _catalog_build_seq


def _store_catalog_entry_locked(scope_key: tuple, entry: _CatalogCacheEntry) -> bool:
    current = _CATALOG_CACHE.get(scope_key)
    if current is not None and current.build_seq > entry.build_seq:
        return False  # a build that started later already published: never roll it back
    _CATALOG_CACHE.pop(scope_key, None)
    _CATALOG_CACHE[scope_key] = entry
    while len(_CATALOG_CACHE) > _MAX_CATALOG_SCOPES:
        _CATALOG_CACHE.pop(next(iter(_CATALOG_CACHE)), None)
    return True


def _store_catalog_entry(scope_key: tuple, entry: _CatalogCacheEntry) -> None:
    with _CATALOG_LOCK:
        _store_catalog_entry_locked(scope_key, entry)


def _build_command_catalog(load_cfg, module_loader) -> tuple[dict, bool]:
    cat = _Catalog()
    _catalog_registry(cat, module_loader)
    warning = plugin_error = ""
    loader_failed = False
    skills: dict[str, dict] = {}
    # Each loader is a degrade boundary: user config, third-party plugin registration and skill
    # files can raise anything, and one failing source must never blank the whole palette.
    try:
        _catalog_quick_commands(cat, load_cfg)
    except Exception as e:
        loader_failed = True
        logger.debug("quick_commands discovery failed", exc_info=True)
        warning = f"quick_commands discovery unavailable: {e}"
    try:
        _catalog_plugin_commands(cat, module_loader)
    except Exception as e:
        loader_failed = True
        logger.debug("plugin command discovery failed", exc_info=True)
        plugin_error = str(e) or type(e).__name__
        warning = warning or f"plugin command discovery unavailable: {e}"
    try:
        collision_note = _catalog_skills(cat, skills, module_loader)  # always runs: skills must list even when a loader failed
        warning = warning or collision_note
    except Exception as e:
        loader_failed = True
        logger.debug("skill discovery failed", exc_info=True)
        warning = f"skill discovery unavailable: {e}"
    sub = {k: v[:] for k, v in module_loader("hermes_cli.commands").SUBCOMMANDS.items()}
    for key, names in cat.plugin_subcommands.items():
        sub.setdefault(key, names[:])
    payload = {
        "pairs": cat.pairs, "sub": sub,
        "canon": cat.canon,
        "commands": cat.commands,
        "categories": [{"name": c, "pairs": rows} for c, rows in cat.cat_map.items()],
        "skills": skills, "skill_count": len(skills), "warning": warning, "plugin_discovery_error": plugin_error,
        "plugin_commands": cat.plugin_commands, "plugin_busy_commands": cat.plugin_busy_commands,
        # ``/old`` -> rendered rename notice: clients answer these before alias or fuzzy matching.
        "retired": module_loader("hermes_cli.commands").retired_command_notices()}
    return payload, loader_failed


def _make_catalog_entry(
    payload: dict, before: _CatalogScopeState, after: _CatalogScopeState, build_seq: int, *, degraded: bool = False,
) -> _CatalogCacheEntry:
    # Label with the registrations the build actually read: ``after`` only when nothing moved, or when
    # this build's own first discovery moved them; a reload racing the build keeps ``before``, so the
    # next lookup misses and rebuilds instead of serving the older plugin section under the new tag.
    tag = before.plugin_tag
    if tag is None or tag == after.plugin_tag or not tag[0]:
        tag = after.plugin_tag
    return _CatalogCacheEntry(
        payload=payload, plugin_tag=tag, config_stamp=before.config_stamp,
        skill_sig=after.skill_sig, reload_gen=before.reload_gen,
        skills_epoch=before.skills_epoch, built_at=time.monotonic(), degraded=degraded, build_seq=build_seq,
    )


def _disk_skill_sig_moved(entry: _CatalogCacheEntry) -> bool:
    """True when the live skill-dir signature differs from the one *entry* was built against."""
    from agent.skill_commands import _skill_dirs_signature
    try:
        return _skill_dirs_signature() != entry.skill_sig
    except Exception:  # health: allow BLE001 -- an unreadable signature must rebuild, not serve stale
        return True


def _schedule_catalog_refresh(scope_key: tuple, stale_payload: dict, load_cfg, module_loader, on_refresh) -> None:
    """Single-flight background rebuild for *scope_key* (caller must hold the active profile/cwd context)."""
    with _CATALOG_LOCK:
        if scope_key in _CATALOG_INFLIGHT:
            return
        _CATALOG_INFLIGHT.add(scope_key)
        cache_gen = _catalog_cache_gen
    from agent.memory_provider import spawn_context_thread

    def _refresh() -> None:
        notify = False
        baseline = stale_payload  # the palette clients hold once this flight retires
        with _CATALOG_LOCK:
            flight_epoch = _skills_changed_epoch
        try:
            build_seq = _next_build_seq()
            before = _catalog_scope_state(load_cfg, module_loader)
            payload, loader_failed = _build_command_catalog(load_cfg, module_loader)
            after = _catalog_scope_state(load_cfg, module_loader)
            entry = _make_catalog_entry(payload, before, after, build_seq, degraded=loader_failed)
            with _CATALOG_LOCK:
                if cache_gen == _catalog_cache_gen and _store_catalog_entry_locked(scope_key, entry):
                    notify = payload != stale_payload
                    baseline = payload if notify else stale_payload
        except Exception:  # health: allow BLE001 -- background refresh must never crash the daemon or clobber cached data
            logger.debug("background command_catalog refresh failed", exc_info=True)
        finally:
            with _CATALOG_LOCK:
                _CATALOG_INFLIGHT.discard(scope_key)
                # A watcher event during the flight may have been answered from this older scan
                # (the refetch joined it): rescan once more so that change still reaches clients.
                follow_up = cache_gen == _catalog_cache_gen and flight_epoch != _skills_changed_epoch
        if follow_up:
            with contextlib.suppress(Exception):
                _schedule_catalog_refresh(scope_key, baseline, load_cfg, module_loader, on_refresh)
        if notify and on_refresh is not None:
            try:
                on_refresh()
            except Exception:  # health: allow BLE001 -- notification failure must not escape daemon thread
                logger.debug("command_catalog refresh notify failed", exc_info=True)

    try:
        spawn_context_thread(_refresh, name="catalog-revalidate", daemon=True).start()
    except BaseException:
        with _CATALOG_LOCK:
            _CATALOG_INFLIGHT.discard(scope_key)
        raise


def command_catalog(load_cfg=None, module_loader=import_module, scope=None, on_refresh=None) -> dict:
    """Registry-backed slash metadata, categorized, no aliases. Discovery failures land in ``warning``
    (skills' message wins, then quick commands', then plugins'); only with no failure does it carry
    the built-in-name collision notice for skills that have no ``/<name>`` (empty when none). A plugin
    discovery failure is also ``plugin_discovery_error`` (empty when it worked), so a client can tell
    "no plugin commands" from "plugin commands unknown" without parsing ``warning``. Quick
    command, plugin command and skill discovery are all home-keyed, so ``scope`` (a context manager
    binding the calling session's profile home and workspace) wraps every loader: project-local skills
    register for the repo the session is actually in (#114359), and a profile-routed palette never
    lists the launch profile's quick/plugin commands. A scope that cannot bind (unknown profile)
    raises out of here — the caller maps it to 4064 like ``complete.slash`` (#124651).

    Previously built scopes with an ``on_refresh`` callback are served stale-while-revalidate: a
    cached palette returns immediately while any stale or degraded scope rescans in a context-bound
    background thread and invokes ``on_refresh`` if the rebuilt palette changed. Callers without
    ``on_refresh`` rebuild stale/degraded entries synchronously so they never receive an unnotified
    stale palette. Explicit reloads (``reload_skills`` / ``reload-plugins``) bypass stale entries
    immediately."""
    if load_cfg is None:
        from hermes_cli.config import load_config_readonly
        load_cfg = load_config_readonly
    with scope if scope is not None else contextlib.nullcontext():
        state = _catalog_scope_state(load_cfg, module_loader)
        entry = _lookup_catalog_entry(state.scope_key) if state.scope_key is not None else None
        if entry is not None and entry.reload_gen == state.reload_gen and entry.plugin_tag == state.plugin_tag:
            stale = (
                entry.degraded
                or (time.monotonic() - entry.built_at) >= _CATALOG_REVALIDATE_FLOOR_S
                or entry.config_stamp != state.config_stamp
                or entry.skills_epoch != state.skills_epoch
                or entry.skill_sig != state.skill_sig
                # No callback to correct a stale answer later: check the disk itself.
                or (on_refresh is None and _disk_skill_sig_moved(entry))
            )
            if not stale:
                return _copy_catalog(entry.payload)
            if on_refresh is not None and state.scope_key is not None:
                _schedule_catalog_refresh(state.scope_key, entry.payload, load_cfg, module_loader, on_refresh)
                return _copy_catalog(entry.payload)
        build_seq = _next_build_seq()
        payload, loader_failed = _build_command_catalog(load_cfg, module_loader)
        if state.scope_key is not None:
            _store_catalog_entry(state.scope_key, _make_catalog_entry(
                payload, state, _catalog_scope_state(load_cfg, module_loader), build_seq, degraded=loader_failed))
        return _copy_catalog(payload)


def slash_completions(text: str = "", scope=None) -> dict:
    """``scope`` binds the calling session's profile and workspace around the skill/bundle lookups
    (home- and cwd-keyed) so the popup offers the project-local skills ``command.dispatch`` accepts
    for that session (#114359)."""
    if not text.startswith("/"):
        return {"items": []}
    from hermes_cli.commands_completion import SlashCommandCompleter
    from prompt_toolkit.document import Document
    from prompt_toolkit.formatted_text import to_plain_text
    from agent.skill_commands import get_interactive_skill_commands
    from agent.skill_bundles import get_skill_bundles
    with scope if scope is not None else contextlib.nullcontext():
        skill_commands, skill_bundles = dict(get_interactive_skill_commands()), dict(get_skill_bundles())
        quick_names: set[str] = set()
        try:
            from hermes_cli.config import load_config_readonly
            qcmds = load_config_readonly().get("quick_commands") or {}
            if isinstance(qcmds, dict):
                quick_names = {str(k).lstrip("/").lower() for k, v in qcmds.items() if isinstance(v, dict)}
        except Exception:
            logger.debug("quick_commands lookup unavailable during slash completion", exc_info=True)
        plugin_cmds: dict[str, str] = {}
        plugin_subs: dict[str, tuple[tuple[str, str], ...]] = {}
        try:
            from hermes_cli.plugins import get_plugin_commands
            from hermes_cli.plugins_context import normalize_plugin_subcommands
            for pname, info in (get_plugin_commands() or {}).items():
                if not isinstance(info, dict) or pname.lower() in quick_names:
                    continue
                plugin_cmds[pname] = str(info.get("description") or "")
                plugin_subs[pname] = normalize_plugin_subcommands(info.get("subcommands"))
        except Exception:
            logger.debug("plugin command lookup unavailable during slash completion", exc_info=True)
    completer = SlashCommandCompleter(
        skill_commands_provider=lambda: skill_commands,
        command_filter=(
            (lambda cmd: cmd.lstrip("/").lower() not in quick_names) if quick_names else None
        ),
        skill_bundles_provider=lambda: skill_bundles,
        plugin_commands_provider=lambda: plugin_cmds,
        plugin_subcommands_provider=lambda: plugin_subs,
    )
    # `kind` reaches the TUI as data (from the providers, not sniffed from ⚡/▣ glyphs):
    # skills/bundles are the only completions for an inline `/skill` typed mid-message.
    skill_names = {key.lstrip("/").lower() for key in (*skill_commands, *skill_bundles)}

    is_arg_stage = " " in text and not text.rsplit(" ", 1)[-1].startswith("/")

    def to_items(doc: Document) -> list[dict]:
        # display/display_meta are FormattedText; the TUI contract is a plain string
        # (the raw list trips Ink's row layout into 1-char truncation).
        return [
            {
                "text": c.text, "display": to_plain_text(c.display) if c.display else c.text,
                "meta": to_plain_text(c.display_meta) if c.display_meta else "",
                "kind": (
                    "skill"
                    if not is_arg_stage and c.text.strip().lstrip("/").lower() in skill_names
                    else "command"
                )}
            for c in completer.get_completions(doc, None)]
    items = to_items(Document(text, len(text)))
    # Rank + bound while a `/token` is under the cursor (the one stage skills are
    # offered at); an argument stage (`/personality `) keeps its command's order.
    if text.rsplit(" ", 1)[-1].startswith("/"):
        score_of = None
        # Command-token stage: the completer only emits name-prefix matches, so merge in
        # catalog entries whose name SUBSTRING or DESCRIPTION words match (name outranks description).
        if " " not in text and len(text) > 1:
            from tui_gateway.slash_fuzzy import fuzzy_rank_slash_items, normalize_slash_search_query
            items, score_of = fuzzy_rank_slash_items(
                items, to_items(Document("/", 1)), normalize_slash_search_query(text))
        usage, origin_of = _skill_usage_lookup()
        items = _rank_slash_completions(items, usage, origin_of, browsing=text == "/", score_of=score_of)
    else:
        items = items[:_SLASH_COMPLETION_LIMIT]
    text_lower = text.lower()
    for extra_text, extra_meta in _SLASH_EXTRAS:
        if extra_text.startswith(text_lower) and not any(item["text"] == extra_text for item in items):
            items.append({**_item(extra_text, extra_meta), "kind": "command"})
    items += _tui_verbose_mode_completions(text)
    if (details_items := _details_completions(text, "/verbose details")) is not None:
        bare = not text[len("/verbose details"):]  # the candidates carry their own leading space
        return {"items": details_items, "replace_from": len(text) if bare else text.rfind(" ") + 1}
    return {"items": items, "replace_from": text.rfind(" ") + 1 if " " in text else 1}
