"""Shared slash discovery data; no server import or session execution runtime.

Transport wrappers own authentication and profile binding before calling these
builders. Keep the legacy catalog and completion semantics identical here.
"""
import contextlib
from importlib import import_module
import logging

logger = logging.getLogger(__name__)

_TUI_HIDDEN: frozenset[str] = frozenset({"sethome", "set-home", "approve", "deny"})

_TUI_EXTRA: list[tuple[str, str, str]] = [
    ("/logs", "Show recent gateway log lines", "TUI"),
    ("/mouse", "Set mouse tracking preset [on|off|toggle|wheel|buttons|all]", "TUI"),
]

_SLASH_EXTRAS = [
    ("/logs", "Show recent gateway log lines"),
    ("/mouse", "Set mouse tracking preset [on|off|toggle|wheel|buttons|all]")]


def _item(
    text: str,
    meta: str,
    display: str | None = None,
    *,
    meta_key: str | None = None,
    meta_vars: dict | None = None,
) -> dict:
    item = {"text": text, "display": display if display is not None else text, "meta": meta}
    if meta_key:
        item["meta_key"] = meta_key
    if meta_vars:
        item["meta_vars"] = meta_vars
    return item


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


def _details_root_meta(candidate: str) -> tuple[str, str]:
    if candidate in _DETAILS_SECTIONS:
        return "section override", "completion.sectionOverride"
    if candidate == "cycle":
        return "cycle global mode", "completion.cycleGlobalMode"
    return "global mode", "completion.globalMode"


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
        return [
            _item(f"{lead}{c}", meta, meta_key=meta_key)
            for c in root_candidates
            for meta, meta_key in (_details_root_meta(c),)
        ]
    if len(parts) == 1 and not trailing:
        prefix = parts[0].lower()
        return [
            _item(c, meta, meta_key=meta_key)
            for c in root_candidates
            if c.startswith(prefix) and c != prefix
            for meta, meta_key in (_details_root_meta(c),)
        ]
    section = parts[0].lower() if parts else ""
    if section not in _DETAILS_SECTIONS:
        return []

    def section_meta(candidate: str) -> tuple[str, str]:
        if candidate == "reset":
            return f"clear {section} override", "completion.clearSectionOverride"
        return f"set {section}", "completion.setSection"
    mode_candidates = (*_DETAILS_MODES, "reset")
    if len(parts) == 1:  # trailing space after the section
        return [
            _item(c, meta, meta_key=meta_key, meta_vars={"section": section})
            for c in mode_candidates
            for meta, meta_key in (section_meta(c),)
        ]
    if len(parts) == 2 and not trailing:
        prefix = parts[1].lower()
        return [
            _item(c, meta, meta_key=meta_key, meta_vars={"section": section})
            for c in mode_candidates
            if c.startswith(prefix) and c != prefix
            for meta, meta_key in (section_meta(c),)
        ]
    return []


# `/verbose` modes only the TUI runs (Ink's /details and /density); the registry's subcommands are the CLI's too.
_TUI_VERBOSE_MODES = (
    ("details", "Control agent detail visibility", "completion.verboseDetails"),
    ("density", "Toggle compact display mode", "completion.verboseDensity"),
)


def _tui_verbose_mode_completions(text: str) -> list[dict]:
    """``/verbose <partial>`` completions for the TUI-only modes (empty for any other text)."""
    head, sep, partial = text.partition(" ")
    if head.lower() != "/verbose" or not sep or " " in partial:
        return []
    word = partial.lower()
    return [{**_item(name, meta, meta_key=meta_key), "kind": "command"} for name, meta, meta_key in _TUI_VERBOSE_MODES
            if name.startswith(word) and name != word]


class _Catalog:
    """Accumulator for commands.catalog: ``pairs`` (every [key, desc]), ``canon`` (lowercase
    key/alias → canonical key), ``commands`` (key → desktop meta) and ordered categories."""

    def __init__(self) -> None:
        self.pairs: list[list[str]] = []
        self.canon: dict[str, str] = {}
        self.commands: dict[str, dict[str, str | None]] = {}
        self.description_keys: dict[str, str] = {}
        self.cat_map: dict[str, list[list[str]]] = {}  # insertion order = category order
        self.plugin_commands: dict[str, str] = {}  # every plugin command, also those a display row hides
        self.plugin_busy_commands: list[str] = []

    def add(self, key: str, desc: str, cat: str, *, description_key: str | None = None) -> None:
        self.canon[key.lower()] = key
        self.pairs.append([key, desc])
        if description_key:
            self.description_keys[key] = description_key
        else:
            self.description_keys.pop(key, None)
        self.cat_map.setdefault(cat, []).append([key, desc])


def _command_category_key(category: str) -> str:
    """Stable presentation id; clients own localized category copy."""
    return {
        "Session": "session",
        "Configuration": "configuration",
        "Tools & Skills": "tools",
        "Info": "info",
        "Exit": "exit",
        "TUI": "tui",
        "User commands": "userCommands",
    }.get(category, "")


def command_presentation_messages(lang: str) -> dict[str, str]:
    """Reuse core command translations and usage hints for the selected TUI language."""
    from agent.i18n import t
    from hermes_cli.commands import COMMAND_REGISTRY

    messages = {}
    for cmd in COMMAND_REGISTRY:
        key = f"slash.{cmd.name}.description"
        description = t(key, lang=lang)
        if description == key:
            description = cmd.description
        if cmd.args_hint:
            description = t("slash.shared.usage_suffix", lang=lang,
                            description=description, name=cmd.name, args_hint=cmd.args_hint)
        messages[f"slash.{cmd.name}"] = description
    return messages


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
        cat.add(f"/{cmd.name}", commands._build_description(cmd), cmd.category, description_key=cmd.name)
        for a in cmd.aliases:
            cat.canon[f"/{a}".lower()] = f"/{cmd.name}"
    for name, desc, category in _TUI_EXTRA:
        # Registry command/alias wins over a colliding TUI extra (e.g. /compact).
        if name.lower() not in cat.canon:
            cat.add(name, desc, category, description_key=name.lstrip("/"))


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
        mode = info.get("argument_mode")
        if mode not in {"options", "text", "mixed"}:
            mode = "text" if str(info.get("args_hint") or "").strip() else None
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


def command_catalog(load_cfg=None, module_loader=import_module, scope=None) -> dict:
    """Registry-backed slash metadata, categorized, no aliases. Discovery failures land in ``warning``
    (skills' message wins, then quick commands', then plugins'); only with no failure does it carry
    the built-in-name collision notice for skills that have no ``/<name>`` (empty when none). A plugin
    discovery failure is also ``plugin_discovery_error`` (empty when it worked), so a client can tell
    "no plugin commands" from "plugin commands unknown" without parsing ``warning``. Quick
    command, plugin command and skill discovery are all home-keyed, so ``scope`` (a context manager
    binding the calling session's profile home and workspace) wraps every loader: project-local skills
    register for the repo the session is actually in (#114359), and a profile-routed palette never
    lists the launch profile's quick/plugin commands. A scope that cannot bind (unknown profile)
    raises out of here — the caller maps it to 4064 like ``complete.slash`` (#124651)."""
    if load_cfg is None:
        from hermes_cli.config import load_config_readonly
        load_cfg = load_config_readonly
    cat = _Catalog()
    _catalog_registry(cat, module_loader)
    warning = plugin_error = ""
    skills: dict[str, dict] = {}
    # Each loader is a degrade boundary: user config, third-party plugin registration and skill
    # files can raise anything, and one failing source must never blank the whole palette.
    with scope if scope is not None else contextlib.nullcontext():
        try:
            _catalog_quick_commands(cat, load_cfg)
        except Exception as e:
            logger.debug("quick_commands discovery failed", exc_info=True)
            warning = f"quick_commands discovery unavailable: {e}"
        try:
            _catalog_plugin_commands(cat, module_loader)
        except Exception as e:
            logger.debug("plugin command discovery failed", exc_info=True)
            plugin_error = str(e) or type(e).__name__
            warning = warning or f"plugin command discovery unavailable: {e}"
        try:
            collision_note = _catalog_skills(cat, skills, module_loader)  # always runs: skills must list even when a loader failed
            warning = warning or collision_note
        except Exception as e:
            logger.debug("skill discovery failed", exc_info=True)
            warning = f"skill discovery unavailable: {e}"
    return {
        "pairs": cat.pairs, "sub": {k: v[:] for k, v in module_loader("hermes_cli.commands").SUBCOMMANDS.items()},
        "canon": cat.canon,
        "commands": cat.commands,
        "description_keys": cat.description_keys,
        "categories": [{"name": c, "key": _command_category_key(c), "pairs": rows} for c, rows in cat.cat_map.items()],
        "skills": skills, "skill_count": len(skills), "warning": warning, "plugin_discovery_error": plugin_error,
        "plugin_commands": cat.plugin_commands, "plugin_busy_commands": cat.plugin_busy_commands,
        # ``/old`` -> rendered rename notice: clients answer these before alias or fuzzy matching.
        "retired": module_loader("hermes_cli.commands").retired_command_notices()}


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
    from hermes_cli.commands import COMMAND_REGISTRY
    from agent.skill_bundles import get_skill_bundles
    with scope if scope is not None else contextlib.nullcontext():
        skill_commands, skill_bundles = dict(get_interactive_skill_commands()), dict(get_skill_bundles())
    completer = SlashCommandCompleter(
        skill_commands_provider=lambda: skill_commands, skill_bundles_provider=lambda: skill_bundles)
    # `kind` reaches the TUI as data (from the providers, not sniffed from ⚡/▣ glyphs):
    # skills/bundles are the only completions for an inline `/skill` typed mid-message.
    skill_names = {key.lstrip("/").lower() for key in (*skill_commands, *skill_bundles)}

    command_keys = {
        f"/{key}": cmd.name
        for cmd in COMMAND_REGISTRY
        for key in (cmd.name, *cmd.aliases)
    }

    def to_items(doc: Document) -> list[dict]:
        # display/display_meta are FormattedText; the TUI contract is a plain string
        # (the raw list trips Ink's row layout into 1-char truncation).
        items = []
        for completion in completer.get_completions(doc, None):
            item = {
                "text": completion.text,
                "display": to_plain_text(completion.display) if completion.display else completion.text,
                "meta": to_plain_text(completion.display_meta) if completion.display_meta else "",
                "kind": (
                    "skill"
                    if completion.text.strip().lstrip("/").lower() in skill_names
                    else "command"
                ),
            }
            token = completion.text if completion.text.startswith("/") else f"/{completion.text}"
            if " " not in doc.text and item["kind"] == "command":
                if description_key := command_keys.get(token):
                    item["meta_key"] = description_key
            items.append(item)
        return items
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
            items.append({**_item(extra_text, extra_meta, meta_key=extra_text.lstrip("/")), "kind": "command"})
    items += _tui_verbose_mode_completions(text)
    if (details_items := _details_completions(text, "/verbose details")) is not None:
        bare = not text[len("/verbose details"):]  # the candidates carry their own leading space
        return {"items": details_items, "replace_from": len(text) if bare else text.rfind(" ") + 1}
    return {"items": items, "replace_from": text.rfind(" ") + 1 if " " in text else 1}
