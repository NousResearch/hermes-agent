"""A card's ``skills`` tag: normalisation and the create-time guard.

Both refuse a tag that cannot run. A phantom skill name used to create (or
dispatch) a card whose worker dies at launch with no visible reason: the
owner-gateway refuses a session whose listed skills resolve to none
(``AuthorityRefusal('unknown_skill')``), the child exits rc=1 with empty
output, and the board log carries only ``[kanban-worker-exit] rc=1``.
"""
from typing import Iterable, Optional


def normalize_task_skills(skills: Optional[Iterable[str]]) -> Optional[list[str]]:
    """Strip/dedupe a skills list. Commas are refused (a comma-joined string must
    not land in one argv slot); toolset names are rejected all at once because
    agents that confuse the two usually pass several."""
    if skills is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    toolset_typos: list[str] = []
    for s in skills:
        if not s:
            continue
        name = str(s).strip()
        if not name:
            continue
        if "," in name:
            raise ValueError(
                f"skill name cannot contain comma: {name!r} "
                f"(pass a list of separate names instead of a comma-joined string)"
            )
        if name.casefold() in _kb.KNOWN_TOOLSET_NAMES:
            toolset_typos.append(name)
            continue
        if name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    if toolset_typos:
        quoted = ", ".join(repr(n) for n in toolset_typos)
        noun = "is a toolset name" if len(toolset_typos) == 1 else "are toolset names"
        raise ValueError(
            f"{quoted} {noun}, not skill name(s). "
            "Put toolsets in the assignee profile's `toolsets:` config "
            "instead of per-task skills. Skills are named skill bundles "
            "(e.g. `blogwatcher`, `github-code-review`); toolsets are runtime "
            "capabilities (e.g. `web`, `browser`, `terminal`)."
        )
    return cleaned


def validate_skills_for_assignee(assignee: Optional[str], skills_list: Optional[list[str]]) -> None:
    """Refuse a create whose tag names a skill the assignee profile cannot resolve.

    Create is the earliest point the mistake is fixable at zero cost, and the
    refusal names each offending skill. Fail-open whenever the answer cannot be
    had — no assignee, no tag, or an unreadable skill tree (a profile dir that
    does not exist yet, a scan error): an infrastructure gap must never block
    card creation, and the dispatcher's own claim-time guard catches what a
    later profile install still leaves phantom.
    """
    if not assignee or not skills_list:
        return
    from hermes_cli.kanban_worker_preflight import unresolved_profile_skills

    unresolved = unresolved_profile_skills(assignee, list(skills_list))
    if not unresolved:  # None = cannot tell (fail open); [] = every tag resolves
        return
    named = ", ".join(repr(name) for name in sorted(unresolved))
    raise ValueError(
        f"assignee {assignee!r} has no skill {named}; a card's skills tag must name skills "
        "installed in the assignee profile — a card whose tags resolve to none spawns a worker "
        "the gateway refuses at launch (an empty rc=1 exit on the board). Fix the tag, install "
        "the skill into that profile, or create the card without skills."
    )


from hermes_cli import kanban_db as _kb  # late-bound: KNOWN_TOOLSET_NAMES lives on the facade (it reads the toolset registry)
