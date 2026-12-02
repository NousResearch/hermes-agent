"""Session source vocabulary: the ``source`` label a session row carries, and which sources have a
person reading the turn as it runs. A leaf (its one import is the stdlib-only session context), so
the ``run_agent`` facade and its siblings import it directly."""

from __future__ import annotations

from typing import Any, Optional

from gateway.session_context import get_session_env

# Sources that label the human conversation an interactive UI transport hosts. A finite ``hermes chat -q`` /
# one-shot child spawned from such a session inherits HERMES_SESSION_SOURCE (the terminal tool bridges the
# session env into child processes) but is NOT that conversation: labelling it ``tui``/``desktop`` lists it
# in the TUI/WebUI pickers as a resumable chat and lets ``hermes -c`` in the TUI continue it (#112550).
# Automation sources (tool, a2a, ...) are inherited on purpose; a Kanban worker's descendants drop its
# gateway-only ``kanban`` label (delegation_context.scrub_kanban_env).
UI_TRANSPORT_SOURCES = frozenset({"tui", "desktop"})

# Finite non-interactive CLI runs (``hermes chat -q``/``--oneshot``, ``hermes -z``) get their own source so human
# pickers hide them without title/cwd heuristics; ``hermes -c`` still treats them as CLI history.
ONESHOT_SOURCE = "oneshot"
CLI_FAMILY_SOURCES = frozenset({"cli", ONESHOT_SOURCE})

# The owner's own local surfaces: the only sources that carry OpenAI Daybreak (agent.daybreak). It is the
# approved account's own access (no third-party or downstream use); a plugin session tagged ``telegram`` is
# someone else's chat even when a local backend builds its agent.
DAYBREAK_SOURCES = UI_TRANSPORT_SOURCES | {"cli"}

# A person reads the turn as it runs: not cron, batch, a messaging chat, or a one-shot run.
ATTENDED_SOURCES = UI_TRANSPORT_SOURCES | {"cli", "acp"}

# Sources nobody types into: a scheduler tick, a webhook or push delivery, a board worker, a third-party tool's
# launch, a script's one-shot run. The session list hides them, and their prompts are not the user's words, so
# external memory providers are told ``agent_context="automation"`` (``memory_runs_unattended``).
AUTOMATED_SOURCES = ("cron", "webhook", "push", "kanban", "tool", ONESHOT_SOURCE)

# A session another agent drives over A2A (gateway.session_a2a): its turns are that agent's words, not the
# user's, but the session list keeps showing it, so it joins the memory rule without joining AUTOMATED_SOURCES.
A2A_SOURCE = "a2a"


def create_surface(source: str) -> str:
    """The ``session.create`` label for a session source: ``desktop`` is the Desktop's platform name for
    the ``gui`` surface (gateway.session_policy.SURFACES), which the create contract does not list."""
    return "gui" if source == "desktop" else source


def session_source_for(platform: Optional[str]) -> str:
    source = str(get_session_env("HERMES_SESSION_SOURCE", "") or "").strip()
    single_query = get_session_env("HERMES_SINGLE_QUERY_SESSION", "") == "1"
    explicit = get_session_env("HERMES_SESSION_SOURCE_EXPLICIT", "") == "1"
    if single_query and not explicit and source in UI_TRANSPORT_SOURCES:
        source = ""
    if single_query and not source and (platform or "cli") == "cli":
        return ONESHOT_SOURCE
    return source or platform or "cli"


def owning_session_source(platform: Optional[str]) -> str:
    """The source of the session being run: a gateway-owned session's frozen launch policy (a ``hermes chat -q``
    the daemon runs is ``oneshot`` there, never in this process's env), else ``session_source_for``."""
    from gateway.session_policy import active_policy
    return getattr(active_policy(), "source", None) or session_source_for(platform)


def finite_run() -> Optional[bool]:
    """Whether the running turn is a finite one (``chat -q`` / ``-z`` off a terminal, ``-c -q``): the gateway
    admission's flag, bound for the turn on the owner and in a managed worker, else the standalone single-query
    marker. ``None`` when nothing says (an interactive or library run)."""
    from gateway.session_finite import finite_turn_required
    finite = finite_turn_required()
    if finite is not None:
        return finite
    return True if get_session_env("HERMES_SINGLE_QUERY_SESSION", "") == "1" else None


def memory_runs_unattended(platform: Optional[str]) -> bool:
    """Nobody types this session: an automated source or another agent (A2A) owns it. Session-scoped on purpose: the gateway reuses one
    agent across a session's turns, so a finite turn on a person's conversation (``-c -q``) and a typed turn on a
    reopened one-shot session are the memory manager's per-turn call, not the label's."""
    source = owning_session_source(platform)
    return source in AUTOMATED_SOURCES or source == A2A_SOURCE


def turn_daybreak_surface() -> Optional[bool]:
    """The gateway's verdict on whether the agent running this turn serves the owner's own chat, for code with no
    agent in hand (a delegation backend's ``route_task``): ``True`` or ``False`` when the gateway judged it (a turn
    it runs, a ``/bg`` task), ``None`` when nothing did (classic CLI, the TUI backend, cron). A gateway-hosted chat's
    platform is the ``local`` transport, and a ``/bg`` task binds no session (it reads as ``cli``), so ``False``
    must refuse whatever the session source says."""
    from agent.subagent_lifecycle import get_active_subagent_parent
    verdict = getattr(get_active_subagent_parent(), "daybreak_surface", None)
    return verdict if isinstance(verdict, bool) else None


def is_attended(agent: Any) -> bool:
    """A delegated child answers its parent, not a person, though its copied context still carries
    the parent's source; a library caller (no platform) has no one reading either."""
    platform = getattr(agent, "platform", None)
    if not platform or platform == "subagent":
        return False
    # A gateway-admitted ``hermes chat -q`` / ``-z`` turn carries its one-shot fact on the admission,
    # not in HERMES_SINGLE_QUERY_SESSION (the daemon never had that env).
    from gateway.session_finite import finite_turn_required
    if finite_turn_required() is True:
        return False
    return session_source_for(platform) in ATTENDED_SOURCES
