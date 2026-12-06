"""What a cron agent picks up from its profile: SOUL.md identity, memory and context files.

Split out of ``cron.scheduler``, which passes the result into ``AIAgent(...)``.
"""

from __future__ import annotations

from agent.profile_context import wants_profile_context, without_profile_context


def cron_agent_context_kwargs(job: dict, disabled_toolsets: list[str], workdir) -> dict:
    """Identity, memory and context-file kwargs: by default SOUL.md always, memory, and project
    context files only with a configured workdir; ``profile_context: false`` drops all of them."""
    if not wants_profile_context(job):
        return without_profile_context(disabled_toolsets)
    return {
        "load_soul_identity": True,
        "skip_context_files": not bool(workdir),
        "skip_memory": False,
        "skip_background_review": True,  # Cron has no human-in-the-loop need for skill/memory review forks (~30K tok/event)
        "disabled_toolsets": disabled_toolsets,
    }
