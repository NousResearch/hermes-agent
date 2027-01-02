"""Shared slash command helpers for skills (CLI and gateway both invoke /skill-name)."""

import json
import logging
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from hermes_constants import display_hermes_home
from utils.files import read_regular_text
from utils.path_safety import validate_within_dir
from agent.prompt_cache_boundary import register_stable_prefix
from agent.skill_preprocessing import load_skills_config as _load_skills_config, preprocess_skill_content
from agent.skill_utils import AMBIGUOUS_SKILL_PREFIX, can_read_skills
from session_rules.turns import (
    _AUTO_LOAD_HEADER_RE,
    _AUTO_LOAD_PREFIX,
    _AUTO_LOAD_SUFFIX_RE,
    _BUNDLE_MARKER,
    _SINGLE_SKILL_INSTRUCTION,
    _SINGLE_SKILL_MARKER,
    _SKILL_INVOCATION_PREFIX,
    _SKILL_NAME_RE,
    _SUPPORTING_FILES_END,
)
# Published here before the storage interface (#149567) moved it; the catalog's OpenViking and Honcho pins import it here.
from session_rules.turns import extract_user_instruction_from_skill_message
from tools.skill_revocation import REVOKED_SKILL_PREFIX, installed_notices

logger = logging.getLogger(__name__)

# Multi-slot skill-command cache keyed by the full resolved identity
# (_resolve_skill_commands_platform(), _resolve_skill_commands_home(),
# _resolve_skill_commands_project()). The previous single-slot memo held ONE
# (platform, home, project) triple; a Desktop serve process whose identity
# flaps across requests (profile-home overrides, per-session project roots)
# missed on every poll and rescanned the whole skills dir ~3x/5s, re-logging
# the collision warnings each time (#104849). Each distinct identity is
# scanned once and memoized; reload_skills() clears every slot. Guards
# publication and the freshness lookup so a reader always sees a consistent
# (key, map) pair. Scanning stays outside the lock (#14536, #74574).
_skill_commands_by_key: dict[tuple, dict[str, dict[str, Any]]] = {}
# Eligible filesystem skills skipped from bare auto-registration solely because their slash slug
# collides with a built-in/retired command; consulted only by explicit skill lookup (#177953).
_colliding_skill_commands_by_key: dict[tuple, dict[str, dict[str, Any]]] = {}
# Keep the last map callers could actually see, even when plugin lifecycle
# invalidation drops the projection cache before /reload skills can diff it.
_last_interactive_skill_commands_by_key: dict[tuple, dict[str, dict[str, Any]]] = {}
# The on-disk signature each published map was scanned at (same key). The one gateway serves every
# local session for its whole lifetime, so a skill installed or removed from another terminal must
# move this signature and rescan on the next lookup instead of waiting for /reload skills (CFG-8).
_skill_commands_sig_by_key: dict[tuple, Optional[tuple]] = {}
# The ``environments:``/``requires_apps:`` verdicts each published map was selected with (same key):
# ``{repr(spec): (spec, offered)}``. Toggling Kanban or installing an app flips one with no skill file
# changing, so a lookup re-asks them before reusing the map.
_OfferGates = dict[str, tuple[dict[str, Any], bool]]
_skill_command_gates_by_key: dict[tuple, _OfferGates] = {}
# Parsed profile-global skill commands keyed by (platform, home):
#   (profile_sig, {skill_md_path_str: (frontmatter, name, description) | None})
# Entries are unfiltered parses: platform/environment/app gates, the disabled set and collisions are
# applied live per workspace, so an app installed later is not hidden by an earlier verdict.
# Reused across workspaces under the same profile so switching repos only scans
# project-local skills while preserving project > local > external precedence.
_profile_skill_commands_by_key: dict[
    tuple[Optional[str], str], tuple[tuple, dict[str, Optional[tuple[dict, str, str]]]]
] = {}
_publish_lock = threading.Lock()
_scan_colliding_sink = threading.local()
# ``\w`` keeps Unicode letters (CJK, Cyrillic) so a ``name: 小说拆条`` skill registers ``/小说拆条``
# instead of slugging to "" and being dropped (#12351); Telegram's ``[a-z0-9_]`` menu limit is
# applied by hermes_cli/commands_platforms.py, not here.
_SKILL_INVALID_CHARS = re.compile(r"[^\w-]")
_SKILL_MULTI_HYPHEN = re.compile(r"-{2,}")


# SQL LIKE pattern for listing queries that recognize scaffolding before the row
# reaches Python (no LIKE wildcards in the prefix, so no ESCAPE clause needed).
SKILL_SCAFFOLD_SQL_LIKE = _SKILL_INVOCATION_PREFIX + "%"
# Gateway auto-load scaffold (see _AUTO_LOAD_PREFIX): recognized by listing queries so
# long auto-load rows get the same head+tail excerpt window and describe shaping.
AUTO_LOAD_SCAFFOLD_SQL_LIKE = _AUTO_LOAD_PREFIX + "%"

# Marks where a preview query joined the head and tail of a long scaffolded
# message; ``describe_skill_invocation`` cuts there rather than show the body.
SKILL_EXCERPT_JOINT = "\x1e"



def slugify_skill_name(name: str) -> str:
    """Normalize a skill/bundle name to a ``/command`` slug (``Foo Bar`` -> ``foo-bar``);
    strips chars (``+``, ``/``) that would make invalid Telegram command names."""
    cmd = _SKILL_INVALID_CHARS.sub("", name.lower().replace(" ", "-").replace("_", "-"))
    return _SKILL_MULTI_HYPHEN.sub("-", cmd).strip("-")


def append_user_instruction(parts: list, instruction: str) -> str:
    """Append the instruction line to ``parts``; return the stable prefix, which
    ends exactly at the instruction marker so (registered with
    ``agent.prompt_cache_boundary``) the cache planner can break on the scaffold.
    Single construction site guarantees the prefix is a byte-prefix of the message.

    Shared by every builder that ends a static skill scaffold with the caller-supplied volatile instruction
    (single-skill invocations, cron job prompts). Keeping construction in one place guarantees the
    registered prefix stays a byte-prefix of the built message — the invariant the request-time split
    depends on. See #81867.
    """
    stable_prefix = "\n".join(parts) + "\n" + _SINGLE_SKILL_INSTRUCTION
    parts.append(f"{_SINGLE_SKILL_INSTRUCTION}{instruction}")
    return stable_prefix


_BUNDLE_LOADED_RE = re.compile(r"^Skills loaded: (.+)$", re.MULTILINE)


def skills_loaded_by_scaffold(content: Any) -> list[str]:
    """Skill names a slash-skill, bundle/stacked or gateway auto-load turn carries inline; ``[]`` for any
    other text. Only a complete activation header counts, so typed text that merely starts like one
    (``[IMPORTANT: The "config" file is broken]``) is not mistaken for a skill load."""
    if not isinstance(content, str):
        return []
    if content.startswith(_AUTO_LOAD_PREFIX):
        return [m.group(1) for m in _AUTO_LOAD_HEADER_RE.finditer(content)] if _AUTO_LOAD_HEADER_RE.match(content) else []
    if not content.startswith(_SKILL_INVOCATION_PREFIX):
        return []
    header = content.split("\n", 1)[0]
    if _BUNDLE_MARKER in header:
        loaded = _BUNDLE_LOADED_RE.search(content)
        return [n.strip() for n in loaded.group(1).split(",") if n.strip()] if loaded else []
    match = _SKILL_NAME_RE.match(content)
    return [match.group(1)] if header.endswith(_SINGLE_SKILL_MARKER) and match and match.group(1) else []


def _resolve_skill_commands_platform() -> Optional[str]:
    """Current platform scope for disabled-skill filtering, or None (CLI, RL,
    scripts). A change invalidates the scan cache so each platform sees its
    own ``skills.platform_disabled`` view.

    Used to detect when the active platform has shifted so :func:`get_skill_commands` can drop a stale cache
    that was populated for a different platform's ``skills.platform_disabled`` view (#14536).
    """
    try:
        from gateway.session_context import get_session_env
        resolved_platform = os.getenv("HERMES_PLATFORM") or get_session_env("HERMES_SESSION_PLATFORM")
    except Exception:
        resolved_platform = os.getenv("HERMES_PLATFORM")
    return resolved_platform or None


def _resolve_skill_commands_home() -> str:
    """Effective Hermes home the scan is scoped to (profiles carry their own
    ``skills.external_dirs``, so a profile switch must invalidate the cache).

    A gateway session can switch between profiles that each carry their own ``skills.external_dirs`` (via
    ``set_hermes_home_override``), but the module-level scan only tracked
    ``_resolve_skill_commands_platform()``. Switching profiles without a platform change left the previous
    profile's skill list cached, so ``get_skill_commands()`` reported a cache miss for skills that only
    exist under the new profile (#88023).
    """
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def _resolve_skill_commands_project() -> Optional[str]:
    """The project root the scan's project skills resolve from (None outside a repo). One multi-session
    host serves sessions in different repos; without this tag the first session's project skills stayed
    published for every other session's ``get_skill_commands`` lookup (#114359)."""
    from agent.skill_utils import find_project_root
    root = find_project_root()
    return str(root) if root is not None else None


def _load_skill_payload(skill_identifier: str, task_id: str | None = None) -> tuple[dict[str, Any], Path | None, str] | None:
    """Load a skill by name/path and return (loaded_payload, skill_dir, display_name)."""
    if not can_read_skills():
        return None
    raw_identifier = (skill_identifier or "").strip()
    if not raw_identifier:
        return None
    try:
        from tools.skills_tool import _skills_dir, skill_view
        from agent.skill_utils import normalize_skill_lookup_name
        normalized = normalize_skill_lookup_name(raw_identifier)
        loaded_skill = json.loads(skill_view(normalized, task_id=task_id, preprocess=False))
    except Exception:
        return None
    if not loaded_skill.get("success"):
        return None
    skill_path = str(loaded_skill.get("path") or "")
    skill_dir = None
    # Prefer the absolute skill_dir from skill_view() (correct for external
    # skills too); fall back to SKILLS_DIR-relative reconstruction for legacy responses.
    if loaded_skill.get("skill_dir"):
        skill_dir = Path(loaded_skill["skill_dir"])
    elif skill_path:
        try:
            skill_dir = _skills_dir() / Path(skill_path).parent
        except Exception:
            skill_dir = None
    return loaded_skill, skill_dir, str(loaded_skill.get("name") or normalized)


def ambiguous_skill_label(identifier: str, payload: dict) -> Optional[str]:
    """``Ambiguous skill name X: use one of <paths>`` when a failed skill_view *payload* is a same-tier
    name collision, the refusal when it is a revoked skill, else None — so preload/cron say why instead of
    "Unknown"/"not found"."""
    if isinstance(payload, dict) and payload.get("revoked"):
        return payload["error"]
    load_names = payload.get("load_names") if isinstance(payload, dict) else None
    return f"{AMBIGUOUS_SKILL_PREFIX}{identifier}: use one of {', '.join(load_names)}" if load_names else None


def _missing_skill_label(identifier: str) -> str:
    """Display form of an identifier that failed to load (failure path only: re-asks skill_view)."""
    try:
        from tools.skills_tool import skill_view
        from agent.skill_utils import normalize_skill_lookup_name
        payload = json.loads(skill_view(normalize_skill_lookup_name(identifier), preprocess=False))
    except Exception:
        return identifier
    return ambiguous_skill_label(identifier, payload) or identifier


def revoked_command_notices() -> dict[str, str]:
    """``{"/command": why it will not load}`` for every installed skill that was revoked, under its folder's
    name and its declared one, unless a skill that is not revoked declares that name."""
    from tools.skills_tool import _declared_skill_name, _skill_catalog, _skills_dir
    revoked = installed_notices(_skills_dir().parent)
    if not revoked:
        return {}
    live = {slugify_skill_name(str(row["name"]))
            for row in _skill_catalog(skip_disabled=True, include_hidden=True) if not row["revoked"]}
    notices: dict[str, str] = {}
    for path, notice in revoked.items():
        for name in (path.name, _declared_skill_name(path / "SKILL.md")):
            if (slug := slugify_skill_name(str(name or ""))) and slug not in live:
                notices.setdefault(f"/{slug}", notice)
    return notices


def revoked_command_notice(command: str) -> str:
    """Why ``/command`` has no skill behind it when it names an installed skill that was revoked, else ``""``.
    The whole name must match (``_`` as ``-``): a partial one still completes to another command."""
    typed = command.lstrip("/").split(" ", 1)[0].lower().replace("_", "-")
    return revoked_command_notices().get(f"/{typed}", "")


def format_missing_skills(missing: list[str]) -> str:
    """One error line for unresolved preload identifiers: ambiguous ones keep their own wording,
    the rest are reported as ``Unknown skill(s): ...``."""
    explained = [m for m in missing if m.startswith((AMBIGUOUS_SKILL_PREFIX, REVOKED_SKILL_PREFIX))]
    unknown = [m for m in missing if m not in explained]
    return "; ".join(explained + ([f"Unknown skill(s): {', '.join(unknown)}"] if unknown else []))


def _inject_skill_config(loaded_skill: dict[str, Any], parts: list[str]) -> None:
    """Append a ``[Skill config: ...]`` block with resolved ``metadata.hermes.config``
    values so the agent needn't read config.yaml. Any failure leaves the message without it."""
    try:
        from agent.skill_utils import extract_skill_config_vars, parse_frontmatter, resolve_skill_config_values
        raw_content = str(loaded_skill.get("raw_content") or loaded_skill.get("content") or "")
        frontmatter, _ = parse_frontmatter(raw_content)
        resolved = resolve_skill_config_values(extract_skill_config_vars(frontmatter))
        if not resolved:
            return
        parts.append("")
        parts.append(f"[Skill config (from {display_hermes_home()}/config.yaml):")
        parts.extend(f"  {key} = {str(value) if value else '(not set)'}" for key, value in resolved.items())
        parts.append("]")
    except Exception:
        pass


_SKILL_DIR_NOTE = (
    "Resolve any relative paths in this skill (e.g. `scripts/foo.js`, "
    "`templates/config.yaml`) against that directory, then run them "
    "with the terminal tool using the absolute path."
)
_SETUP_SKIPPED_NOTE = (
    "Required environment setup was skipped. Continue loading the skill "
    "and explain any reduced functionality if it matters."
)


def _setup_note(loaded_skill: dict[str, Any]) -> Optional[str]:
    if loaded_skill.get("setup_skipped"):
        return _SETUP_SKIPPED_NOTE
    return loaded_skill.get("gateway_setup_hint") or (
        loaded_skill.get("setup_note") if loaded_skill.get("setup_needed") else None
    ) or None


def _supporting_files(loaded_skill: dict[str, Any], skill_dir: Path | None) -> list[str]:
    """Skill-relative support file paths: from ``linked_files`` or a disk walk."""
    linked = (loaded_skill.get("linked_files") or {}).values()
    supporting = [Path(entry).as_posix() for entries in linked if isinstance(entries, list) for entry in entries]
    if not supporting and skill_dir:
        for subdir in ("references", "templates", "scripts", "assets"):
            if validate_within_dir(skill_dir / subdir, skill_dir):
                continue  # linked out of the skill: its file names are not this skill's
            files = sorted((skill_dir / subdir).rglob("*"))
            # as_posix so listed paths match the footer's examples (scripts/foo.js)
            # on every OS — str(relative_to) emits backslashes on Windows.
            supporting += [f.relative_to(skill_dir).as_posix() for f in files if f.is_file() and not f.is_symlink()]
    return supporting


def _build_skill_message(
    loaded_skill: dict[str, Any],
    skill_dir: Path | None,
    activation_note: str,
    user_instruction: str = "",
    runtime_note: str = "",
    session_id: str | None = None,
) -> str:
    """Format a loaded skill into a user/system message payload."""
    from tools.skills_tool import _skills_dir
    # Preprocess first so downstream blocks see the expanded content.
    content = preprocess_skill_content(
        str(loaded_skill.get("content") or ""), skill_dir, session_id, skills_cfg=_load_skills_config(),
    )
    parts = [activation_note, "", content.strip()]
    # Absolute skill dir lets the agent run bundled scripts without a skill_view() round-trip.
    if skill_dir:
        parts += ["", f"[Skill directory: {skill_dir}]", _SKILL_DIR_NOTE]
    _inject_skill_config(loaded_skill, parts)
    setup_note = _setup_note(loaded_skill)
    if setup_note:
        parts += ["", f"[Skill setup note: {setup_note}]"]
    supporting = _supporting_files(loaded_skill, skill_dir)
    if supporting and skill_dir:
        try:
            skill_view_target = str(skill_dir.relative_to(_skills_dir()))
        except ValueError:
            skill_view_target = str(loaded_skill.get("name") or skill_dir.name)
        parts += ["", "[This skill has supporting files (paths relative to the skill directory above):]"]
        parts += [f"- {sf}" for sf in supporting]
        parts.append(
            f'\nLoad any of these with skill_view(name="{skill_view_target}", '
            f'file_path="<path>"), or run scripts directly by absolute path '
            f"(e.g. `node {skill_dir}{_SUPPORTING_FILES_END}"
        )
    stable_prefix = None
    if user_instruction:
        parts.append("")
        # Everything before the volatile instruction is a stable scaffold; the
        # registered boundary lets the cache planner break there (see append_user_instruction).
        # Everything before the caller-supplied instruction is a stable scaffold; declare the exact boundary
        # so the Anthropic cache planner can put a breakpoint on it instead of caching the whole message as
        # one atomic block (#81867). The static instruction prose stays on the stable side; the volatile
        # instruction (webhook payload, ticket IDs, timestamps) and any runtime note ride in the tail.
        stable_prefix = append_user_instruction(parts, user_instruction)
    if runtime_note:
        parts += ["", f"[Runtime note: {runtime_note}]"]
    message = "\n".join(parts)
    if stable_prefix is not None and message.startswith(stable_prefix) and len(message) > len(stable_prefix):
        register_stable_prefix(stable_prefix)
    return message


def _render_skill_block(
    loaded: tuple[dict[str, Any], Path | None, str], activation_note: str, task_id: str | None, **message_kwargs: str,
) -> str:
    """Bump Curator usage tracking (never fatal) and build the message block for one loaded skill."""
    loaded_skill, skill_dir, skill_name = loaded
    try:
        # Track active usage for Curator lifecycle management (#17782)
        # Track active usage for Curator lifecycle management (#17782)
        # Track active usage for Curator lifecycle management (#17782)
        from tools.skill_usage import bump_use
        bump_use(skill_name, task_id=task_id)
    except Exception:
        pass
    return _build_skill_message(loaded_skill, skill_dir, activation_note, session_id=task_id, **message_kwargs)


def _scaffold_header(
    subject: str, loaded_names: list[str], *, lead_lines: list[str] | None = None,
    missing: list[str] | None = None, disabled: list[str] | None = None,
    extra_instruction: str = "", user_instruction: str = "",
) -> str:
    """Header for multi-skill messages (bundles and stacked invocations).
    ``subject`` must end in " skill bundle" so the bundle-format extractor applies."""
    lines = [
        f"[IMPORTANT: The user has invoked the {subject}, "
        f"loading {len(loaded_names)} skills together. Treat every skill below "
        "as active guidance for this turn.]",
        "",
        *(lead_lines or []),
        f"Skills loaded: {', '.join(loaded_names)}",
    ]
    if missing:
        lines.append(f"Skills missing (skipped): {', '.join(missing)}")
    if disabled:
        lines.append(f"Skills disabled for this platform (skipped): {', '.join(disabled)}")
    if extra_instruction:
        lines += ["", f"Bundle instruction: {extra_instruction}"]
    if user_instruction:
        lines += ["", f"User instruction: {user_instruction}"]
    return "\n".join(lines)


_SCAN_SKIP_PARTS = {'.git', '.github', '.hub', '.archive', '.locks'}


def skill_command_collision_note(name: str) -> Optional[str]:
    """User-facing note when *name*'s slash slug is a core command (name or alias), else None.

    The single source of the collision predicate: ``scan_skill_commands`` uses it to skip
    auto-registration (the shadowing guard from 370ebf2d3 — the skill map is consulted before
    built-in handlers), and the ``/skills`` listing plus the command palette render the note so
    the skipped skill is explained where the user looks, not only in the log.
    """
    from hermes_cli.commands import resolve_command, retired_command
    cmd_name = slugify_skill_name(name)
    # A retired name stays reserved: it answers its rename notice on every surface.
    if not cmd_name or (resolve_command(cmd_name) is None and retired_command(cmd_name) is None):
        return None
    return f"slash command /{cmd_name} unavailable — name taken by built-in; use /skill {name}"


def _offered_now(spec: dict[str, Any]) -> bool:
    from tools.skills_tool import skill_matches_apps, skill_matches_environment
    return skill_matches_environment(spec) and skill_matches_apps(spec)


def _skill_offered(frontmatter: dict[str, Any], gates: _OfferGates) -> bool:
    """Whether *frontmatter* passes its offer-time gates; each distinct declaration is asked once per scan
    and recorded in *gates*, published beside the map it selected."""
    spec = {field: frontmatter[field] for field in ("environments", "requires_apps") if frontmatter.get(field)}
    if not spec:
        return True
    key = repr(spec)
    if key not in gates:
        gates[key] = (spec, _offered_now(spec))
    return gates[key][1]


def _offer_gates_hold(gates: _OfferGates) -> bool:
    return all(_offered_now(spec) == offered for spec, offered in gates.values())


def _published_offer_gates(home: str) -> list[tuple[str, dict[str, Any], bool]]:
    """``(key, spec, offered)`` of every gate behind *home*'s published disk and plugin command maps."""
    with _publish_lock:
        published = [gates for key, gates in _skill_command_gates_by_key.items() if key[1] == home]
        if home in _plugin_skill_commands_by_home:
            published.append(_plugin_skill_commands_by_home[home][2])
    return [(key, spec, offered) for gates in published for key, (spec, offered) in gates.items()]


def _scan_skill_md(
    skill_md: Path, disabled: set, seen_names: set, commands: dict[str, dict[str, Any]], gates: _OfferGates,
    colliding: Optional[dict[str, dict[str, Any]]] = None,
) -> Optional[tuple[dict, str, str]]:
    """Register one SKILL.md in *commands* (no-op when filtered or colliding). Returns its unfiltered
    parse ``(frontmatter, name, description)`` (None for a skipped path) so callers may cache it."""
    from tools.skills_tool import _parse_frontmatter
    if any(part in _SCAN_SKIP_PARTS for part in skill_md.parts):
        return None
    frontmatter, body = _parse_frontmatter(read_regular_text(skill_md))
    description = frontmatter.get('description', '') or next(
        (line.strip()[:80] for line in body.strip().split('\n') if line.strip() and not line.strip().startswith('#')),
        '',
    )
    parsed = (frontmatter, frontmatter.get('name', skill_md.parent.name), description)
    _register_skill_command(skill_md, parsed, disabled, seen_names, commands, gates, colliding)
    return parsed


def _register_skill_command(
    skill_md: Path, parsed: Optional[tuple[dict, str, str]], disabled: set, seen_names: set,
    commands: dict[str, dict[str, Any]], gates: _OfferGates,
    colliding: Optional[dict[str, dict[str, Any]]] = None,
) -> None:
    """Apply the live offer-time filters to one parsed SKILL.md and register its command."""
    from tools.skills_tool import skill_matches_platform
    if parsed is None:
        return
    frontmatter, name, description = parsed
    # OS gate is hard; environment gate (kanban/docker/s6) is offer-time only.
    if not skill_matches_platform(frontmatter) or not _skill_offered(frontmatter, gates):
        return
    if name in seen_names or name in disabled:
        return
    seen_names.add(name)
    cmd_name = slugify_skill_name(name)
    if not cmd_name:
        return
    cmd_key = f"/{cmd_name}"
    entry = {"name": name, "description": description or f"Invoke the {name} skill",
             "skill_md_path": str(skill_md), "skill_dir": str(skill_md.parent)}
    # A collision with a core command (name or alias) skips auto-registration; the skill stays
    # loadable via /skill <name>. The same predicate feeds the /skills + palette notes.
    if skill_command_collision_note(name) is not None:
        logger.warning("Skill %r generates slash command '/%s' which collides with a core Hermes command; "
                       "skipping auto-registration. Use '/skill %s' instead.", name, cmd_name, name)
        if colliding is not None:
            colliding.setdefault(cmd_key, entry)
        return
    # Dedup on the slug too: "git_helper" and "git-helper" normalize the same.
    # First-wins preserves project > local > external precedence.
    if cmd_key in commands:
        logger.warning("Skill %r maps to slash command %s already claimed by %r; keeping the first and skipping this one.",
                       name, cmd_key, commands[cmd_key]["name"])
        return
    commands[cmd_key] = entry


def _profile_signature_from(signature: Optional[tuple]) -> Optional[tuple]:
    """Strip project-tier roots from *signature* so workspaces under one profile share its cache."""
    if not (isinstance(signature, tuple) and len(signature) == 3 and isinstance(signature[0], tuple)):
        return None
    from agent.skill_utils import TIER_PROJECT
    from tools.skills_tool import skill_search_dirs
    try:
        roots, _ = skill_search_dirs()
    except OSError:
        return None
    if len(roots) != len(signature[0]):
        return None
    global_roots = tuple(sig for (tier, _d), sig in zip(roots, signature[0]) if tier != TIER_PROJECT)
    return (global_roots, signature[1], signature[2])


def _scan_skill_command_pair() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Scan skill dirs and return ``(commands, colliding)`` published atomically under ``_publish_lock``.
    Builds local maps and publishes once at the end: writing straight into the
    global exposed partial results to overlapping scans, which then logged
    bogus "already claimed" collisions against their own incumbents."""
    if not can_read_skills():
        return {}, {}
    platform, home, project = (
        _resolve_skill_commands_platform(), _resolve_skill_commands_home(), _resolve_skill_commands_project(),
    )
    key = (platform, home, project)
    # Taken BEFORE the scan: an install racing the scan moves it, so the next lookup rescans.
    signature = _skill_dirs_signature()
    profile_key = (platform, home)
    profile_sig = _profile_signature_from(signature)
    cached_profile: dict[str, Optional[tuple[dict, str, str]]] | None = None
    if profile_sig is not None:
        with _publish_lock:
            # A direct scan_skill_commands() call on an already-fresh scope is an explicit rescan.
            explicit_rescan = key in _skill_commands_by_key and _skill_commands_sig_by_key.get(key) == signature
            if not explicit_rescan:
                slot = _profile_skill_commands_by_key.get(profile_key)
                if slot is not None and slot[0] == profile_sig:
                    cached_profile = dict(slot[1])
                    _profile_skill_commands_by_key.pop(profile_key, None)
                    _profile_skill_commands_by_key[profile_key] = slot
    commands: dict[str, dict[str, Any]] = {}
    colliding: dict[str, dict[str, Any]] = {}
    gates: _OfferGates = {}
    new_profile_entries: dict[str, Optional[tuple[dict, str, str]]] = {}
    scan_ok = False
    try:
        from agent.skill_utils import TIER_PROJECT
        from tools.skills_tool import _get_disabled_skill_names, _skill_catalog
        disabled = _get_disabled_skill_names()
        seen_names: set = set()
        # Only names skill_view resolves to exactly this file get a /command: the shared catalog applies
        # project > local > create_dir > external precedence (live profile dir, #67277) and leaves
        # same-tier duplicates to their exact paths (`/skill a/one`), so a bare slug never guesses.
        # Hidden rows too: the gate that hides a skill now is recorded, so the map follows when it opens.
        for entry in _skill_catalog(include_hidden=True):
            if entry["status"] != "unique":
                continue
            path, path_str = Path(entry["path"]), str(entry["path"])
            cacheable = profile_sig is not None and entry.get("tier") != TIER_PROJECT
            try:
                if cacheable and cached_profile is not None and path_str in cached_profile:
                    _register_skill_command(path, cached_profile[path_str], disabled, seen_names, commands, gates, colliding)
                else:
                    parsed = _scan_skill_md(path, disabled, seen_names, commands, gates, colliding)
                    if cacheable:
                        new_profile_entries[path_str] = parsed
            except Exception:
                logger.debug("Skipping skill %s during command scan", path, exc_info=True)
        scan_ok = True
    except Exception:
        logger.debug("Skill command scan failed", exc_info=True)
    # Publish the scanned maps atomically: a reader must see a consistent
    # (key, commands, colliding) triple. Only the publish/lookup pair is locked;
    # the scan above (file I/O, deferred imports) stays outside it (#14536, #74574).
    with _publish_lock:
        if scan_ok and profile_sig is not None and (new_profile_entries or cached_profile is None):
            existing = _profile_skill_commands_by_key.get(profile_key)
            merged = dict(existing[1]) if (existing is not None and existing[0] == profile_sig) else {}
            merged.update(new_profile_entries)
            _profile_skill_commands_by_key.pop(profile_key, None)
            _profile_skill_commands_by_key[profile_key] = (profile_sig, merged)
            while len(_profile_skill_commands_by_key) > _MAX_CACHED_SCOPES:
                _profile_skill_commands_by_key.pop(next(iter(_profile_skill_commands_by_key)), None)
        _skill_commands_sig_by_key[key] = signature
        _skill_command_gates_by_key[key] = gates
        _colliding_skill_commands_by_key[key] = colliding
        _publish_scope(_skill_commands_by_key, key, commands)
    return commands, colliding


def scan_skill_commands() -> dict[str, dict[str, Any]]:
    """Scan skill dirs and return {"/skill-name": {name, description, skill_md_path, skill_dir}}."""
    commands, colliding = _scan_skill_command_pair()
    sink = getattr(_scan_colliding_sink, "target", None)
    if sink is not None:
        sink[id(commands)] = colliding
    return commands


# The most scopes the change watcher signs per pass (each is one ~1 ms stat walk).
_MAX_WATCHED_SCOPES = 32
# Scopes kept resident (LRU). Each distinct (platform, profile, project) keeps a whole command map; a
# long-lived gateway visiting many repos would otherwise keep one per repo forever. An evicted scope
# rescans on its next lookup, exactly as after /reload skills.
_MAX_CACHED_SCOPES = 2 * _MAX_WATCHED_SCOPES


# One recency order for every per-scope table: separate orders let a scope used recently in one table be
# the oldest in another, so evicting by either dropped a live scope's /reload skills baseline.
_scope_recency: dict[tuple, None] = {}


def _publish_scope(table: Optional[dict], key: tuple, value: Any = None) -> None:
    """Mark ``key`` most recently used (storing ``value`` in ``table`` unless it is None); past the cap,
    the least recently used scope leaves every per-scope table together. Caller holds ``_publish_lock``."""
    if table is not None:
        table[key] = value
    _scope_recency.pop(key, None)
    _scope_recency[key] = None
    while len(_scope_recency) > _MAX_CACHED_SCOPES:
        stale = next(iter(_scope_recency))
        for scoped in (_scope_recency, _skill_commands_by_key, _colliding_skill_commands_by_key,
                       _skill_commands_sig_by_key, _skill_command_gates_by_key,
                       _last_interactive_skill_commands_by_key):
            scoped.pop(stale, None)


def _recent_watched_scopes() -> list[tuple[str, Optional[str]]]:
    """Up to ``_MAX_WATCHED_SCOPES`` unique ``(home, project)`` scopes, preferring most recently
    used ones from ``_scope_recency`` and sorted for deterministic signature ordering."""
    with _publish_lock:
        live = set(_skill_commands_by_key)
        ordered = [k for k in reversed(_scope_recency) if k in live]
        if len(ordered) < len(live):
            seen_keys = set(ordered)
            ordered.extend(k for k in _skill_commands_by_key if k not in seen_keys)
    chosen: list[tuple[str, Optional[str]]] = []
    seen_scopes: set[tuple[str, Optional[str]]] = set()
    for _platform, home, project in ordered:
        if not home:
            continue
        pair = (home, project)
        if pair in seen_scopes:
            continue
        seen_scopes.add(pair)
        chosen.append(pair)
        if len(chosen) >= _MAX_WATCHED_SCOPES:
            break
    chosen.sort(key=lambda item: (item[0], "" if item[1] is None else item[1]))
    return chosen


def published_scope_baseline_differs(home: str, project: Optional[str], live: Any) -> bool:
    """Whether *live* (the watcher's signature for ``(home, project)``) differs from the baseline
    the scope's command map was published at.

    The change watcher only diffs scopes it already signed on its previous poll; a scope a client
    fetched (publishing its map) just before a skill landed is new to the watcher, so the published
    baseline is the only record of what that client saw. False when no baseline exists or any
    baseline matches. Baselines published under another messaging platform carry that platform's
    ``platform_disabled`` set, so only their tree and OS components are compared.
    An offer-gate row (its key in *project*'s place) compares with the verdict it was published at.
    """
    if verdicts := {offered for key, _spec, offered in _published_offer_gates(home) if key == project}:
        return live not in verdicts
    ambient = _resolve_skill_commands_platform()
    with _publish_lock:
        baselines = [(platform, sig) for (platform, h, p), sig in _skill_commands_sig_by_key.items()
                     if h == home and p == project and sig is not None]
    if not baselines:
        return False
    for platform, sig in baselines:
        if platform == ambient:
            if sig == live:
                return False
        elif (isinstance(sig, tuple) and isinstance(live, tuple) and len(sig) == len(live) == 3
              and sig[0] == live[0] and sig[2] == live[2]):
            return False
    return True


def published_scopes_signature() -> tuple:
    """Signature of every skill scope a session has resolved commands for, plus the ambient one.

    One gateway serves sessions in several profiles and repos; each published ``(platform, home,
    project)`` key names a scope whose roots (that profile's skills/external dirs, that repo's trusted
    project skills) a viewer is looking at. The change watcher (``skills.changed``) compares this, so
    an install in a session's repo B notifies viewers even when the gateway was launched in repo A.
    Each profile's live offer verdicts follow as ``(home, gate key, offered)`` rows: an app installed or
    Kanban toggled changes the menu with no file moving.
    Only command maps/catalogs refetch; a conversation's stored system prompt is never rebuilt.
    """
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.skills_tool import root_signature_memo
    scopes = _recent_watched_scopes()

    # One memo for the whole pass: scopes of the same profile share that profile's skills root, and
    # re-walking it per scope cost 27x the walk on a gateway serving many profiles (#146538).
    with root_signature_memo():
        rows = [("", None, _skill_dirs_signature())]
        offers: dict[tuple[str, str], bool] = {}
        for home, project in scopes:
            home_token = set_hermes_home_override(home)
            # No project: an empty session cwd would fall back to the process cwd; "/" resolves no repo.
            cwd_token = set_session_cwd(project or os.path.sep)
            try:
                rows.append((home, project, _skill_dirs_signature()))
                for gate, spec, _offered in _published_offer_gates(home):
                    if (home, gate) not in offers:
                        offers[home, gate] = _offered_now(spec)
            finally:
                reset_session_cwd(cwd_token)
                reset_hermes_home_override(home_token)
    return (*rows, *((home, gate, offered) for (home, gate), offered in sorted(offers.items())))


def _skill_dirs_signature() -> Optional[tuple]:
    """Stat-cheap change signature of every skill root (the catalog's own: the mtime and child names of
    every directory the catalog walks, depth-bounded, plus the disabled set and the platform). None when
    it cannot be computed (a root that cannot be stat'ed), which keeps the published map rather than
    rescanning on every lookup. Any other error raises: the catalog scan itself takes the same signature
    unguarded (``tools.skills_tool._skill_catalog``), and a swallowed bug would pin a stale map silently."""
    from tools.skills_tool import _get_disabled_skill_names, skill_search_dirs, _skills_scan_signature
    try:
        roots, _active = skill_search_dirs()
        return _skills_scan_signature([d for _tier, d in roots], _get_disabled_skill_names())
    except OSError:
        logger.debug("Skill dir signature failed", exc_info=True)
        return None


def _get_skill_command_pair() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return ``(commands, colliding)`` from a single ``_publish_lock`` snapshot or scan."""
    if not can_read_skills():
        return {}, {}
    key = (_resolve_skill_commands_platform(), _resolve_skill_commands_home(), _resolve_skill_commands_project())
    with _publish_lock:
        cached = _skill_commands_by_key.get(key)
        cached_colliding = _colliding_skill_commands_by_key.get(key, {}) if cached is not None else {}
        scanned_at = _skill_commands_sig_by_key.get(key)
        gates = _skill_command_gates_by_key.get(key, {})
        if cached is not None:
            _publish_scope(None, key)
    if cached is not None:
        # A skill installed or removed from another terminal moves the dir signature: rescan, so the
        # long-lived gateway's palette and dispatch see it without /reload skills (CFG-8).
        current = _skill_dirs_signature()
        if current is None or scanned_at is None:
            return cached, cached_colliding
        if current == scanned_at:
            if _offer_gates_hold(gates):
                return cached, cached_colliding
            with _publish_lock:  # not an explicit rescan: the files did not move, so reuse their parses
                _skill_commands_sig_by_key.pop(key, None)
    # Scan outside the lock — file I/O and deferred imports; concurrent scans
    # are safe since each builds its own pair and returns it directly even if evicted immediately.
    sink: dict[int, dict[str, dict[str, Any]]] = {}
    prev = getattr(_scan_colliding_sink, "target", None)
    _scan_colliding_sink.target = sink
    try:
        commands = scan_skill_commands()
    finally:
        _scan_colliding_sink.target = prev
    return commands, sink.get(id(commands), {})


def get_skill_commands() -> dict[str, dict[str, Any]]:
    """Return the current skill commands mapping (scan first if empty). Rescans
    when the platform scope (one gateway serving Telegram and Discord) or the
    active profile's home (Desktop profile switch) or the session's project root (two sessions in two
    repos) changes, so each sees its own ``platform_disabled`` / ``external_dirs`` / project-skill view.
    A flipped ``environments:`` / ``requires_apps:`` verdict re-selects from the parsed files.

    See #14536, #88023, #114359, #104849.
    """
    return _get_skill_command_pair()[0]


# Plugin projection cache. The projection re-parses every plugin SKILL.md and sits on the
# per-keystroke completion path (94 ms per Tab measured with 60 plugin skills), so it is reused
# per profile home while its tag holds: the resolved Hermes home (plugin managers are home-keyed,
# so profiles never share a registry) plus the registered qualified names (a plugin enable/disable/
# install changes them), and while the offer-gate verdicts it was selected with hold. Bounded by
# ``_MAX_CACHED_SCOPES`` (LRU) so switching profiles A->B->A stays warm instead of thrashing a single
# slot. ``reload_skills()`` drops it explicitly.
# Each slot stores ``(tag, commands, gates, colliding)`` atomically under ``_publish_lock``.
_plugin_skill_commands_by_home: dict[
    str, tuple[tuple, dict[str, dict[str, Any]], _OfferGates, dict[str, dict[str, Any]]]
] = {}
_reload_generation = 0


def skill_commands_reload_generation() -> int:
    """Monotonic counter bumped on explicit skill/plugin-skill reloads."""
    return _reload_generation


def published_skill_signature(key: tuple) -> Any:
    """Published dir signature for *key* from memory (None when absent; zero disk I/O)."""
    with _publish_lock:
        return _skill_commands_sig_by_key.get(key)


def invalidate_plugin_skill_commands() -> None:
    """Drop the cached plugin skill projections."""
    global _reload_generation
    with _publish_lock:
        _plugin_skill_commands_by_home.clear()
        _reload_generation += 1


def _get_plugin_skill_command_pair() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from agent.skill_utils import get_disabled_skill_names
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_cli.plugins_content import plugin_skill_owners
    from hermes_cli.plugins_discovery import _get_disabled_plugins
    from hermes_constants import get_hermes_home

    discover_plugins()  # no-op once this home is discovered
    manager = get_plugin_manager()
    metadata = manager.list_plugin_skill_metadata()
    home_key = str(get_hermes_home())
    tag = (home_key, tuple(str(m.get("name") or "") for m in metadata))
    with _publish_lock:
        slot = _plugin_skill_commands_by_home.get(home_key)
        if slot is not None and slot[0] == tag:
            _plugin_skill_commands_by_home.pop(home_key, None)
            _plugin_skill_commands_by_home[home_key] = slot
            cached_slot = slot
        else:
            cached_slot = None
    if cached_slot is not None and _offer_gates_hold(cached_slot[2]):
        commands, colliding = cached_slot[1], cached_slot[3]
    else:
        commands, colliding = _scan_plugin_skill_commands(manager, metadata, tag)
    disabled = get_disabled_skill_names()
    disabled_plugins = _get_disabled_plugins()
    if not disabled and not disabled_plugins:
        return commands, colliding

    def _enabled(table: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            key: info for key, info in table.items()
            if not (info["name"] in disabled or info["name"].split(":", 1)[1] in disabled
                    or plugin_skill_owners(manager, info["name"]) & disabled_plugins)
        }

    return _enabled(commands), _enabled(colliding)


def get_plugin_skill_commands() -> dict[str, dict[str, Any]]:
    """Project enabled plugin skills into the interactive-only slash namespace (``/plugin:skill``).

    Config disable lists (``skills.disabled``, ``plugins.disabled``) are applied on EVERY call, so a
    config-only disable takes effect without a rescan.
    """
    return _get_plugin_skill_command_pair()[0]


def _scan_plugin_skill_commands(
    manager, metadata: list, tag: tuple,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build the plugin skill projection and publish ``(commands, colliding)`` with its tag atomically."""
    from tools.skills_tool import _parse_frontmatter, skill_matches_platform

    with _publish_lock:
        gen = _reload_generation
    commands: dict[str, dict[str, Any]] = {}
    colliding: dict[str, dict[str, Any]] = {}
    gates: _OfferGates = {}
    for entry in metadata:
        qualified = str(entry.get("name") or "").strip()
        if ":" not in qualified:
            continue
        skill_md = manager.find_plugin_skill(qualified)
        if skill_md is None or not skill_md.is_file():
            continue
        try:
            parsed, _ = _parse_frontmatter(read_regular_text(skill_md, errors="replace"))
        except OSError:
            continue
        # Offer from the file we will actually load, not registration-time hints.
        if not (skill_matches_platform(parsed) and _skill_offered(parsed, gates)):
            continue
        key = f"/{qualified.lower()}"
        info = {
            "name": qualified, "description": str(parsed.get("description") or entry.get("description")
                                                  or f"Invoke the {qualified} plugin skill").strip(),
            "skill_identifier": qualified, "skill_md_path": str(skill_md),
            "skill_dir": str(skill_md.parent), "source": "plugin",
        }
        if key in commands:
            logger.warning("Plugin skill %r collides with an existing slash command; skipping", qualified)
            continue
        if skill_command_collision_note(qualified) is not None:
            logger.warning("Plugin skill %r collides with an existing slash command; skipping", qualified)
            colliding.setdefault(key, info)
            continue
        commands[key] = info
    with _publish_lock:
        if _reload_generation == gen:
            _plugin_skill_commands_by_home.pop(tag[0], None)
            _plugin_skill_commands_by_home[tag[0]] = (tag, commands, gates, colliding)
            while len(_plugin_skill_commands_by_home) > _MAX_CACHED_SCOPES:
                _plugin_skill_commands_by_home.pop(next(iter(_plugin_skill_commands_by_home)), None)
    return commands, colliding


def _merge_interactive_skill_commands(
    filesystem_commands: dict[str, dict[str, Any]], plugin_commands: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge interactive sources with filesystem commands winning collisions."""
    commands = dict(filesystem_commands)
    for command, info in plugin_commands.items():
        if command in commands:
            logger.warning("Plugin skill %r collides with %r; keeping the first", command, commands[command]["name"])
        else:
            commands[command] = info
    return commands


def get_interactive_skill_commands() -> dict[str, dict[str, Any]]:
    """Filesystem skills plus profile-scoped plugin skills; never use for
    messaging/native command menus (plugin skills are CLI/TUI/desktop only)."""
    if not can_read_skills():
        return {}
    identity = (_resolve_skill_commands_platform(), _resolve_skill_commands_home(), _resolve_skill_commands_project())
    commands = _merge_interactive_skill_commands(get_skill_commands(), get_plugin_skill_commands())
    with _publish_lock:
        _publish_scope(_last_interactive_skill_commands_by_key, identity, dict(commands))
    return commands


def get_explicit_skill_commands() -> dict[str, dict[str, Any]]:
    """Interactive skills plus eligible skills skipped from bare auto-registration due to a
    built-in command collision; for explicit skill lookup only (never bare slash menus)."""
    if not can_read_skills():
        return {}
    fs_commands, fs_colliding = _get_skill_command_pair()
    filesystem = dict(fs_commands)
    for cmd_key, info in fs_colliding.items():
        filesystem.setdefault(cmd_key, info)
    plugin_commands, plugin_colliding = _get_plugin_skill_command_pair()
    plugins = dict(plugin_commands)
    for cmd_key, info in plugin_colliding.items():
        plugins.setdefault(cmd_key, info)
    return _merge_interactive_skill_commands(filesystem, plugins)


def diff_command_snapshots(before: dict[str, str], after: dict[str, str]) -> dict[str, Any]:
    """Diff two {name: description} snapshots into added/removed/unchanged/total.
    Removed entries carry the pre-rescan description (the file may be gone)."""
    return {
        "added": [{"name": n, "description": after[n]} for n in sorted(set(after) - set(before))],
        "removed": [{"name": n, "description": before[n]} for n in sorted(set(before) - set(after))],
        "unchanged": sorted(set(after) & set(before)),
        "total": len(after),
    }


def command_snapshot(cmds: dict[str, dict[str, Any]]) -> dict[str, str]:
    """``{"/slug": info}`` -> ``{"slug": description}`` for diff_command_snapshots."""
    return {key.lstrip("/"): (info or {}).get("description") or "" for key, info in cmds.items()}


def reload_skills() -> dict[str, Any]:
    """Re-scan skill dirs and return a diff of the slash-command map (``added``
    / ``removed`` / ``unchanged`` / ``total`` / ``commands``; descriptions are the
    full frontmatter field). Does NOT invalidate the skills system-prompt cache:
    skills are called by name, so ``/reload skills`` costs no cache reset. The
    plugin projection is rebuilt too, so a plugin enabled/disabled/installed
    since the last scan shows up without a restart."""
    key = (_resolve_skill_commands_platform(), _resolve_skill_commands_home(), _resolve_skill_commands_project())
    with _publish_lock:
        before_commands = _last_interactive_skill_commands_by_key.get(key)
        _publish_scope(None, key)
    if before_commands is None:
        # Preserve only a previously published view. A first-ever reload has
        # no before-state, so discoveries correctly appear as additions.
        with _publish_lock:
            before_commands = dict(_skill_commands_by_key.get(key, {}))
            cached_plugin = _plugin_skill_commands_by_home.get(key[1])
            if cached_plugin is not None:
                for command, info in cached_plugin[1].items():
                    if command not in before_commands:
                        before_commands[command] = info
    before = command_snapshot(before_commands)
    with _publish_lock:
        # Clear the entire multi-slot cache: a skill edit could affect any
        # platform/profile combination, so every cached identity must rescan.
        _skill_commands_by_key.clear()
        _colliding_skill_commands_by_key.clear()
        _skill_commands_sig_by_key.clear()
        _skill_command_gates_by_key.clear()
        _profile_skill_commands_by_key.clear()
    from tools.skills_tool import clear_skills_cache
    clear_skills_cache()  # the scan reads the shared catalog; an explicit reload must not hit its TTL
    invalidate_plugin_skill_commands()
    new_commands = scan_skill_commands()
    effective_commands = _merge_interactive_skill_commands(new_commands, get_plugin_skill_commands())
    after = command_snapshot(effective_commands)
    result = diff_command_snapshots(before, after)
    with _publish_lock:
        _publish_scope(_last_interactive_skill_commands_by_key, key, effective_commands)
    result["commands"] = len(effective_commands)
    return result


def resolve_skill_command_key(command: str, *, interactive: bool = False) -> Optional[str]:
    """Resolve a user-typed slash command, or return None.

    Try the exact qualified spelling before the filesystem skill slug fallback,
    where underscores and hyphens are interchangeable for Telegram. Native
    callers retain the filesystem-only lookup; plugin skills are interactive.
    """
    return resolve_slash_key(command, get_interactive_skill_commands() if interactive else get_skill_commands())


def resolve_slash_key(command: str, table: Mapping[str, Any]) -> Optional[str]:
    """``command`` -> ``"/slug"`` when present in *table* (``_`` normalized to ``-``), else None."""
    if not command:
        return None
    exact_key = f"/{command.lower()}"
    if exact_key in table:
        return exact_key
    cmd_key = f"/{command.replace('_', '-').lower()}"
    return cmd_key if cmd_key in table else None


def build_skill_invocation_message(
    cmd_key: str, user_instruction: str = "", task_id: str | None = None, runtime_note: str = "",
    *, include_colliding: bool = False, commands: Optional[Mapping[str, dict[str, Any]]] = None,
) -> Optional[str]:
    """Build the user message for a skill slash command, or None if not found."""
    if commands is None:
        commands = get_explicit_skill_commands() if include_colliding else get_interactive_skill_commands()
    skill_info = commands.get(cmd_key)
    loaded = _load_skill_payload(skill_info.get("skill_identifier") or skill_info["skill_dir"], task_id=task_id) if skill_info else None
    if not loaded:
        return None
    note = (f'[IMPORTANT: The user has invoked the "{loaded[2]}" skill, indicating they want '
            "you to follow its instructions. The full skill content is loaded below.]")
    return _render_skill_block(loaded, note, task_id, user_instruction=user_instruction, runtime_note=runtime_note)


# Stacked slash-skill invocations — `/skill-a /skill-b do XYZ` loads every
# leading skill (up to _MAX_STACKED_SKILLS). The message reuses the BUNDLE
# scaffolding markers so the memory extractor needs no new plumbing.
_MAX_STACKED_SKILLS = 5


def split_stacked_skill_commands(rest: str, *, interactive: bool = False) -> tuple[list[str], str]:
    """Consume further leading ``/skill`` tokens from *rest* (text after the first
    matched command); stops at the first non-skill (or repeated) token, which
    starts the user instruction. Returns ``(extra_cmd_keys, remaining_instruction)``.
    Native callers (messaging gateway) must pass ``interactive=False``: plugin
    skills are interactive-only and must not resolve here."""
    keys: list[str] = []
    remaining = rest or ""
    while len(keys) < _MAX_STACKED_SKILLS - 1:
        stripped = remaining.lstrip()
        if not stripped.startswith("/"):
            break
        token, tail = (stripped.split(None, 1) + [""])[:2]
        cmd_key = resolve_skill_command_key(token.lstrip("/"), interactive=interactive)
        if cmd_key is None or cmd_key in keys:
            break
        keys.append(cmd_key)
        remaining = tail
    return keys, remaining.strip()


def build_stacked_skill_invocation_message(
    cmd_keys: list[str], user_instruction: str = "", task_id: str | None = None,
    *, include_colliding: bool = False, commands: Optional[Mapping[str, dict[str, Any]]] = None,
) -> Optional[tuple[str, list[str], list[str]]]:
    """Build the user message for a stacked multi-skill slash invocation:
    ``(message, loaded_skill_names, missing_skill_names)``, or ``None`` when no skill loaded.
    Keys come from ``split_stacked_skill_commands``; native callers only ever pass filesystem keys."""
    if commands is None:
        commands = get_explicit_skill_commands() if include_colliding else get_interactive_skill_commands()
    keys = [k for k in cmd_keys if k]
    loaded_names, missing, _disabled, skill_blocks = _load_skill_blocks(
        keys,
        lambda cmd_key: _load_skill_payload(commands[cmd_key].get("skill_identifier") or commands[cmd_key]["skill_dir"], task_id=task_id) if cmd_key in commands else None,
        lambda name: f'[Loaded as part of the stacked skill invocation "{name}".]',  # bundle block marker
        task_id, missing_label=lambda k: k.lstrip("/"),
    )
    if not skill_blocks:
        return None
    typed = " ".join(keys)
    header = _scaffold_header(f'"{typed}" stacked skill bundle', loaded_names, missing=missing, user_instruction=user_instruction)
    return ("\n\n".join([header, *skill_blocks]), loaded_names, missing)


def _disabled_skill_names(platform: str | None = None) -> set:
    """Operator-disabled skill names (empty set when config is unreadable)."""
    try:
        from agent.skill_utils import get_disabled_skill_names
        return get_disabled_skill_names(platform=platform)
    except Exception:
        return set()


def _load_skill_blocks(
    identifiers: list[str], load, activation_note, task_id: str | None, *,
    missing_label=lambda ident: ident, disabled_names: set | None = None, disabled_as_missing: bool = False,
    already_loaded: set | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Load each distinct identifier via *load* and render its block; returns
    ``(loaded_names, missing, disabled, blocks)``. With *disabled_names*, members
    whose canonical (LOADED — identifiers may be paths) name or identifier is
    disabled go to ``disabled`` (or ``missing`` when *disabled_as_missing*).
    Canonical names in *already_loaded* (e.g. skills.auto_load) count as resolved
    but render no block, so one skill never lands in the prompt twice."""
    loaded_names: list[str] = []
    missing: list[str] = []
    disabled: list[str] = []
    blocks: list[str] = []
    seen: set[str] = set()
    for identifier in identifiers:
        if not identifier or identifier in seen:
            continue
        seen.add(identifier)
        loaded = load(identifier)
        if not loaded:
            missing.append(missing_label(identifier))
            continue
        skill_name = loaded[2]
        if disabled_names and (skill_name in disabled_names or identifier in disabled_names
                               or (":" in skill_name and skill_name.split(":", 1)[1] in disabled_names)):
            if disabled_as_missing:
                missing.append(identifier)
            else:
                disabled.append(skill_name or identifier)
            continue
        if already_loaded and skill_name in already_loaded:
            loaded_names.append(skill_name)
            continue
        blocks.append(_render_skill_block(loaded, activation_note(skill_name), task_id))
        loaded_names.append(skill_name)
    return loaded_names, missing, disabled, blocks


def build_preloaded_skills_prompt(
    skill_identifiers: list[str], task_id: str | None = None, excluded_loaded_names: set[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Load skills for session-wide CLI/TUI preloading; returns (prompt_text,
    loaded_skill_names, missing_identifiers). Disabled skills count as missing:
    this path bypasses the scan-time filter, and ``hermes -s <skill>`` must not
    force-load an operator-disabled skill. *excluded_loaded_names* are canonical
    names the session already carries (skills.auto_load): they resolve as loaded
    but are not rendered again.

    Disabled skills are treated the same as missing ones: this loads via a raw identifier straight into
    ``_load_skill_payload``, bypassing ``get_skill_commands()``'s scan-time disabled filter — mirrors the
    bundle-invocation gate (#59156).
    """
    if not can_read_skills():
        return "", [], list(skill_identifiers)
    loaded_names, missing, _disabled, prompt_parts = _load_skill_blocks(
        [(raw or "").strip() for raw in skill_identifiers],
        lambda identifier: _load_skill_payload(identifier, task_id=task_id),
        lambda name: (f'[IMPORTANT: The user launched this CLI session with the "{name}" skill '
                      "preloaded. Treat its instructions as active guidance for the duration of this "
                      "session unless the user overrides them.]"),
        task_id, missing_label=_missing_skill_label, disabled_names=_disabled_skill_names(),
        disabled_as_missing=True, already_loaded=excluded_loaded_names,
    )
    return "\n\n".join(prompt_parts), loaded_names, missing


def resolve_auto_load_skills(user_config: dict | None = None) -> list[str]:
    """``skills.auto_load`` from *user_config* (else the active profile config), deduplicated;
    empty when unset, malformed, or the config is unreadable."""
    if user_config is None:
        try:
            from hermes_cli.config import load_config_readonly
            user_config = load_config_readonly()
        except Exception:
            return []
    skills_block = user_config.get("skills") if isinstance(user_config, dict) else None
    auto_load = skills_block.get("auto_load") if isinstance(skills_block, dict) else None
    if not isinstance(auto_load, list):
        return []
    names = [entry.strip() for entry in auto_load if isinstance(entry, str) and entry.strip()]
    return list(dict.fromkeys(names))


def warm_auto_load_lookup() -> None:
    """Gateway boot: parse the skill names an auto-load lookup compares, for the launch profile. Fills only the
    content-digest memo (``skills_tool._memo_parse``) and the declared-name stat cache. Every lookup still checks
    each file: one ``os.stat`` answers only for a file on a local POSIX filesystem (ext4, xfs, btrfs, zfs, tmpfs,
    overlay, apfs, hfs, ufs) whose (dev, ino, mtime, ctime, size) is unchanged and last changed over 2 s ago;
    anything else (an edit, a recent change, Windows, FAT/exFAT, NFS/SMB/FUSE or an unknown filesystem) is read
    again, so an edit shows up on the next chat. Loads no skill and records no use."""
    if not can_read_skills() or not resolve_auto_load_skills():
        return
    from agent.skill_utils import iter_skill_index_files
    from tools.skills_tool import _declared_skill_name, _skills_dir
    for skill_md in iter_skill_index_files(_skills_dir(), "SKILL.md"):
        _declared_skill_name(skill_md)


def build_auto_load_prompt(
    task_id: str | None = None, user_config: dict | None = None, home_override: Path | None = None,
) -> tuple[str, list[str], list[str]]:
    """Render ``skills.auto_load`` as fully loaded skill blocks for a new session; returns
    ``(prompt_text, loaded_names, missing)``. Missing and operator-disabled names are reported,
    never raised: a typo in config must not block session start on any surface.

    *home_override* makes home resolution EXPLICIT (same seam as ``build_skills_system_prompt``): the config,
    the disabled list and the ``<home>/skills`` lookup all resolve under that home, so a gateway build thread
    that lost the HERMES_HOME ContextVar cannot pin the launch profile's skills into another profile's prompt.
    """
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    if not can_read_skills():
        return "", [], []
    home_token = set_hermes_home_override(str(home_override)) if home_override is not None else None
    try:
        auto_skills = resolve_auto_load_skills(user_config)
        if not auto_skills:
            return "", [], []
        loaded_names, missing, _disabled, prompt_parts = _load_skill_blocks(
            auto_skills,
            lambda identifier: _load_skill_payload(identifier, task_id=task_id),
            lambda name: (f'[IMPORTANT: The "{name}" skill is auto-loaded via config (skills.auto_load). '
                          "Treat its instructions as active guidance for the duration of this session unless "
                          "the user overrides them.]"),
            task_id, disabled_names=_disabled_skill_names(), disabled_as_missing=True,
        )
        return "\n\n".join(prompt_parts), loaded_names, missing
    finally:
        if home_token is not None:
            reset_hermes_home_override(home_token)
