"""memagent — a memory sub-agent for long-running project work.

``/memagent`` wakes a small, separately configured model that curates the conversation into
three tiers: the current task's thought graph, a per-project memory book, and the shared book
that travels across projects. The main model keeps receiving a short, relevant packet instead
of carrying the whole transcript, and a new conversation started in the same directory picks
up where the previous one stopped.

``register(ctx)`` is the whole public surface; the runtime does the work:

- :mod:`.runtime` — hook wiring, recall, background curation, session continuity;
- :mod:`.curator` — the sub-agent prompt, parser and deterministic fallback;
- :mod:`.thoughts` — the task-level thought graph (FOLD / FLUSH / prune);
- :mod:`.store` — project and shared books, per-session task files, promotion;
- :mod:`.recall` — the budgeted memory packet;
- :mod:`.workspace` — project root detection and on-disk layout;
- :mod:`.settings` — tunables under ``plugins.entries.memagent.settings``;
- :mod:`.commands` — the ``/memagent`` verb table.
"""

from __future__ import annotations

from typing import Any

from .commands import Commands
from .runtime import MemAgentRuntime

__all__ = ["register"]


def register(ctx: Any) -> None:
    """Wire the runtime into the plugin host: one aux slot, three hooks, one command."""
    runtime = MemAgentRuntime(ctx)
    ctx.register_auxiliary_task(
        "memagent",
        display_name="Memory sub-agent",
        description=(
            "Curates the current conversation into task, project and shared memory for long "
            "project work (/memagent). Point it at a small local model to keep the cost low."
        ),
        defaults={"timeout": 120},
    )
    ctx.register_hook("pre_llm_call", runtime.on_pre_llm_call)
    ctx.register_hook("post_llm_call", runtime.on_post_llm_call)
    ctx.register_hook("on_session_open", runtime.on_session_open)
    ctx.on_unload(runtime.drain)
    ctx.register_command(
        "memagent",
        Commands(runtime),
        description="Wake the memory sub-agent for this project.",
        args_hint="[on|off|status|show|distill|forget|path]",
        busy_policy="dispatch",
    )
