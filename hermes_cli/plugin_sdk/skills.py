"""Read-only SDK adapters for the native on-disk skill catalog and resolver."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from hermes_cli.plugin_host_wire import restore
from hermes_sdk.services import SkillDiscovery, SkillDiscoveryContext, SkillResolution, SkillRoot

if TYPE_CHECKING:
    from .activation import Registrar


def require_skill_discovery() -> None:
    from agent.safe_worker_policy import safe_worker_enabled
    from tools.context import host_feature_refusal

    if refusal := host_feature_refusal("skills", "Skill discovery"):
        raise PermissionError(refusal)
    if safe_worker_enabled():
        raise PermissionError("Skill discovery is unavailable in safe workers.")


def _context() -> tuple[SkillDiscoveryContext, list[tuple[int, Path]]]:
    from agent.runtime_cwd import resolve_agent_cwd
    from hermes_constants import assert_named_profile_home_live, get_hermes_home
    from tools.skills_tool import skill_search_dirs

    home = get_hermes_home()
    assert_named_profile_home_live(home)
    cwd = resolve_agent_cwd()
    roots, active = skill_search_dirs()
    context = SkillDiscoveryContext(
        home, active, tuple(SkillRoot(tier, path) for tier, path in roots), cwd,
    )
    return context, roots


def skill_discovery() -> SkillDiscovery:
    from tools.skills_tool import _skill_catalog, skill_lookup_path_error

    context, roots = _context()
    selectors = tuple(
        row["load_name"]
        for row in _skill_catalog(fresh=True, roots=roots)
        if row["load_name"] and not skill_lookup_path_error(row["load_name"])
    )
    return SkillDiscovery(context, selectors)


def _same_native_path(path: Path, eligible: Path) -> bool:
    # Match the native resolver's symlink deduplication, not its byte-identical copy ranking.
    # Keep the native winner's lexical path in the response.
    try:
        return path.resolve(strict=True) == eligible.resolve(strict=True)
    except (OSError, RuntimeError):
        return False


def resolve_skill(selector: str) -> SkillResolution:
    from tools.skills_tool import _owning_search_dir, _skill_catalog, locate_skill, skill_lookup_path_error

    context, roots = _context()
    if error := skill_lookup_path_error(selector):
        return SkillResolution(context, selector, error=error)

    rows = _skill_catalog(fresh=True, roots=roots)
    eligible = [row for row in rows if row["load_name"] == selector]
    # A colliding declared name is not an eligible selector, but the native resolver can
    # explain the ambiguity. Never pass an unlisted path or another alias to direct lookup.
    collision = any(row["name"] == selector and row["status"] == "ambiguous" for row in rows)
    if eligible or collision:
        error_json, directory, path = locate_skill(selector, None, roots)
        if error_json is not None:
            reason = json.loads(error_json)
            return SkillResolution(
                context, selector, error=reason["error"], matches=tuple(map(Path, reason.get("matches", ()))),
                load_names=tuple(reason.get("load_names", ())), hint=reason.get("hint"),
                revoked=reason.get("revoked", False), available_skills=tuple(reason.get("available_skills", ())),
            )
        if directory is not None and path is not None:
            dirs = [root for _, root in roots]
            owner = _owning_search_dir(path, dirs)
            if any(path == row["path"] or (
                owner == row["root"] == _owning_search_dir(row["path"], dirs)
                and _same_native_path(path, row["path"])
            ) for row in eligible):
                return SkillResolution(context, selector, directory=directory, path=path)
    return SkillResolution(context, selector, error="Skill selector is not currently eligible for on-disk discovery.")


def _skill_discovery(ctx: Registrar, check: Callable[[], None]) -> SkillDiscovery:
    check()
    return restore(ctx.policy.skill_discovery(), SkillDiscovery)


def _resolve_skill(ctx: Registrar, check: Callable[[], None], selector: str) -> SkillResolution:
    check()
    return restore(ctx.policy.resolve_skill(selector), SkillResolution)
