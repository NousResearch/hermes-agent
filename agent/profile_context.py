"""Whether a session runs inside its profile's personal context, and what leaving it out means.

A profile's personal context is what a session picks up from the profile's home rather than from
the job or route that started it: the ``SOUL.md`` identity, the built-in memory store
(``MEMORY.md`` / ``USER.md``) and the memory tool that reads and writes it, an external memory
provider, the background memory/skill review that writes back after a turn, context-file
discovery (``AGENTS.md``, ``.hermes.md``, ...), and the profile's past conversations
(``session_search`` over its state.db).

A cron job or webhook route whose behaviour must be reproducible from the text it ships with sets
``profile_context: false``. Its session runs on the default identity and on its own prompt, skills
and tools alone, so a hand-edited note in the profile cannot change what it does. Interactive
sessions never take this path.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

PROFILE_CONTEXT_KEY = "profile_context"
# Toolsets that read or write the profile's own state rather than the job's.
_PROFILE_TOOLSETS = ("memory", "session_search")


def read_profile_context(value: Any) -> Optional[bool]:
    """A stored ``profile_context`` value: None when unset, else an explicit boolean.

    Anything else is refused rather than coerced: ``"false"`` would read as truthy and silently
    keep the personal context its author meant to drop."""
    if value is None or isinstance(value, bool):
        return value
    raise ValueError(f"{PROFILE_CONTEXT_KEY} must be true or false, got {value!r}")


def wants_profile_context(config: Any) -> bool:
    """Whether a cron job or webhook route runs inside the profile's personal context (unset: yes)."""
    value = read_profile_context(config.get(PROFILE_CONTEXT_KEY)) if isinstance(config, dict) else None
    return True if value is None else value


def without_profile_context(disabled_toolsets: Optional[Iterable[str]]) -> dict[str, Any]:
    """``AIAgent`` keyword arguments for a session that runs without the profile's personal context.

    ``disabled_toolsets`` is the caller's denylist. The memory toolset joins it because naming
    ``memory`` among the enabled toolsets loads ``MEMORY.md`` / ``USER.md`` even with
    ``skip_memory`` set (agent_init._init_memory); ``session_search`` joins it because it reads
    the profile's own conversations."""
    disabled: list[str] = list(disabled_toolsets or [])
    for toolset in _PROFILE_TOOLSETS:
        if toolset not in disabled:
            disabled.append(toolset)
    return {
        "load_soul_identity": False,
        "skip_context_files": True,
        "skip_memory": True,
        "skip_background_review": True,
        "disabled_toolsets": disabled,
    }
