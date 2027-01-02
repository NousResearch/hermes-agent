"""The ``hermes insights`` advice on tool descriptions: which ones every request carries although few sessions
use the tool, and a ``tools.tool_search.defer`` list that would load them on demand instead.

Read-only. The tool list of a running conversation never changes (prompt cache); the user applies the advice in
config.yaml and new conversations follow it."""

from __future__ import annotations

import logging
import textwrap

from agent.skill_utils import parse_config_string_list
from hermes_cli.config import load_config
from tools.deferral import classify_tools, estimate_tokens_from_schemas, load_config_readonly
from tools.schemas import get_tool_definitions
from tools.toolsets import _get_platform_tools, session_disabled_toolsets

logger = logging.getLogger(__name__)

_RARE_PCT = 20  # used in fewer sessions than this: a candidate to defer (the cut-off Cursor published)
_COMMON_PCT = 50  # deferred, yet used in at least this many sessions
# Never suggested, however rarely a sample used them: the file and terminal tools any task can need on its first
# step, and tools the model must think of by itself (deferring ``clarify`` cut its use from 18 of 18 to 7 of 18).
_KEEP = frozenset({"read_file", "write_file", "patch", "search_files", "terminal", "execute_code",
                   "clarify", "memory", "skills_list", "skill_view", "skill_manage"})
# Clients without a tool configuration of their own: their sessions start from the CLI's.
_CLI_CONFIGURED = frozenset({"tui", "desktop", "tool", "oneshot"})


def _served_tools(platform: str) -> tuple[dict[str, int], frozenset[str]]:
    """``(always-loaded tool -> tokens of its description, served tools the config's list defers)`` for a new
    *platform* session, split as the runtime splits them. Empty when tool search is off: a list would do nothing."""
    config = load_config_readonly()
    if config.enabled == "off":
        return {}, frozenset()
    settings = load_config()
    enabled = _get_platform_tools(settings, "cli" if platform in _CLI_CONFIGURED else platform)
    disabled = session_disabled_toolsets(parse_config_string_list((settings.get("agent") or {}).get("disabled_toolsets")),
                                         platform, oneshot=platform == "oneshot")
    defs = get_tool_definitions(enabled_toolsets=sorted(enabled), disabled_toolsets=disabled, quiet_mode=True,
                                skip_tool_search_assembly=True)
    loaded, deferred = classify_tools(defs, config.effective_defer_tools)
    return ({td["function"]["name"]: estimate_tokens_from_schemas([td]) for td in loaded},
            frozenset(td["function"]["name"] for td in deferred) & config.effective_defer_tools)


def tool_context_lines(platform: str, tool_sessions: dict[str, set[str]], header: list[str]) -> list[str]:
    """The section, or nothing when there is no advice. *tool_sessions* maps each tool to the *platform* sessions
    that used it: they must be sessions of the platform whose tool list is priced here."""
    total = len(set().union(*tool_sessions.values()))
    try:
        loaded, deferred = _served_tools(platform)
    except Exception:
        logger.warning("insights: no tool advice, the tool list of %s could not be read", platform, exc_info=True)
        return []

    def reach(name: str) -> float:
        return len(tool_sessions.get(name, ())) / total * 100

    rare = sorted((name for name in loaded if name not in _KEEP and reach(name) < _RARE_PCT),
                  key=lambda name: (-loaded[name], name))
    common = sorted(name for name in deferred if reach(name) >= _COMMON_PCT)
    if not rare and not common:
        return []
    lines = [*header, f"  Always-loaded tools take ~{sum(loaded.values()):,} tokens of every {platform} request, without tool",
             f"  search itself ({total} {platform} sessions measured)."]
    if rare:
        lines += [f"  Always loaded, but used in under {_RARE_PCT}% of those sessions "
                  f"(~{sum(loaded[name] for name in rare):,} tokens):", f"  {'Tool':<28} {'Reach':>7} {'Tokens':>8}"]
        lines += [f"  {name:<28} {reach(name):>6.1f}% {loaded[name]:>8,}" for name in rare]
        # An explicit list replaces the current one, so it has to repeat what is deferred today.
        complete = [*sorted(load_config_readonly().effective_defer_tools), *rare]
        lines += ["", "  To load them only when needed, put this in config.yaml. It keeps what is deferred today",
                  "  and applies to every platform. Leave out any tool you want ready at all times.",
                  "", "    tools:", "      tool_search:", "        defer:",
                  *textwrap.wrap(f"[{', '.join(complete)}]", width=78, initial_indent=" " * 10,
                                 subsequent_indent=" " * 11, break_long_words=False, break_on_hyphens=False)]
    if common:
        lines += ["", f"  Deferred, but used in {_COMMON_PCT}% or more of those sessions. Off the list, they save a lookup:",
                  *(f"  {name:<28} {reach(name):>6.1f}%" for name in common)]
    return [*lines, ""]
