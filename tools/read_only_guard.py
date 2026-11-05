"""Read-only dispatch boundary for unattended runs (fail-closed at tool dispatch).

Pattern borrowed from OpenBot's proactive restriction (`server/src/proactive/restriction.ts`):
when a run has nobody watching it (cron job, ``-q`` single query, programmatic platform like
webhook/api_server), every tool call is checked AT DISPATCH against a positive read-only
allowlist — never by telling the model in the system prompt. Anything not positively
read-only (file writes, terminal, execute_code, delegation, messaging, memory writes,
unknown/plugin tools, and MCP servers not explicitly allowlisted) is refused with a governed
refusal payload instead of being executed.

Enabled per unattended context via config.yaml ``approvals`` block:
``cron_read_only`` / ``single_query_read_only`` / ``unattended_read_only`` (default false),
plus ``read_only_mcp_servers`` (allowlist of MCP server names still permitted). A present but
malformed flag fails closed (treated as ON); a malformed server list fails closed to empty.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

# Positive read-only allowlist. Everything else is refused while the guard is active.
# Deliberately excludes anything effect-capable, including unknown/plugin tool names:
# an unrecognised tool is NOT read-only just because we don't know it.
READ_ONLY_TOOL_NAMES = frozenset({
    "read_file", "search_files", "session_search", "skill_view", "skills_list",
    "web_search", "web_extract", "vision_analyze",
    "browser_snapshot", "browser_get_images", "browser_console", "read_terminal",
})


@dataclass(frozen=True)
class ReadOnlyPolicy:
    """Active read-only policy for the current run: which context triggered it and which
    MCP servers (by server name) are still allowed."""
    context: str  # "cron" | "single_query" | "unattended"
    allowed_mcp_servers: frozenset[str] = frozenset()


# Explicit per-run override (set by run starters / tests). When set, it wins over detection.
_active_policy: ContextVar[Optional[ReadOnlyPolicy]] = ContextVar(
    "hermes_read_only_policy", default=None)


@contextmanager
def read_only_guard(policy: Optional[ReadOnlyPolicy]) -> Iterator[None]:
    """Explicitly activate (or clear) the read-only policy for the current context."""
    token = _active_policy.set(policy)
    try:
        yield
    finally:
        _active_policy.reset(token)


def mcp_server_of(tool_name: str) -> str:
    """Extract the MCP server name from a tool name: ``mcp__<server>__<tool>`` (current
    spelling) or legacy ``mcp_<server>_<tool>``. Empty for non-MCP tools."""
    if tool_name.startswith("mcp__"):
        parts = tool_name.split("__")
        return parts[1] if len(parts) >= 3 else ""
    if tool_name.startswith("mcp_"):
        return tool_name[len("mcp_"):].split("_", 1)[0]
    return ""


def is_read_only_allowed(tool_name: str, policy: ReadOnlyPolicy) -> bool:
    """True only for tools positively known read-only, or MCP tools whose server is
    allowlisted. Fail closed for everything else."""
    if tool_name in READ_ONLY_TOOL_NAMES:
        return True
    server = mcp_server_of(tool_name)
    return bool(server) and server in policy.allowed_mcp_servers


def read_only_refusal(tool_name: str, context: str) -> str:
    """Governed refusal returned to the model (JSON error body, bounded). Never executes
    the real tool and never dangles the call."""
    msg = (
        f"Tool '{tool_name}' is not available in this unattended read-only run ({context}). "
        "Unattended runs may only use read-only tools (file/web reads, search, snapshots). "
        "If this action is required, run it in an interactive session, or allowlist the MCP "
        "server via approvals.read_only_mcp_servers."
    )
    return json.dumps(
        {"error": msg, "refusal": "read_only_unattended", "tool": tool_name},
        ensure_ascii=False,
    )


# --------------------------------------------------------------------------
# Context detection + config (reuses the approval system's session-scoped env
# so cron/-q/webhook turns are recognised identically, incl. cross-process).
# --------------------------------------------------------------------------

_CONTEXT_CONFIG_KEYS = {
    "cron": "cron_read_only",
    "single_query": "single_query_read_only",
    "unattended": "unattended_read_only",
}


def _detect_unattended_context() -> Optional[str]:
    """Which unattended context the current turn runs in, if any (same detectors the
    approval gate uses)."""
    from tools.approval_context import (
        _is_cron_approval_context,
        _is_single_query_approval_context,
        _is_unattended_platform_approval_context,
    )
    if _is_cron_approval_context():
        return "cron"
    if _is_single_query_approval_context():
        return "single_query"
    if _is_unattended_platform_approval_context():
        return "unattended"
    return None


def _approvals_config() -> dict:
    """Live (cached) approvals config block; read-only contract — never mutate."""
    try:
        from hermes_cli.config import load_config_readonly
        return load_config_readonly().get("approvals", {}) or {}
    except Exception as e:
        logger.warning("read-only guard: failed to load approvals config: %s", e)
        return {}


_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off", ""}


def _flag_value(raw) -> bool:
    """Parse a boolean-ish config flag. Absent (None) = default off; present but malformed
    fails CLOSED (treated as ON) so a broken config can never silently widen the run."""
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        v = raw.strip().lower()
        if v in _TRUTHY:
            return True
        if v in _FALSY:
            return False
    logger.warning("read-only guard: malformed read_only flag %r — failing closed (ON)", raw)
    return True


def _mcp_servers_value(raw) -> frozenset[str]:
    """Parse read_only_mcp_servers; anything but a list of names fails closed to empty."""
    if isinstance(raw, (list, tuple, set)):
        return frozenset(str(s).strip() for s in raw if str(s).strip())
    if raw not in (None, "", []):
        logger.warning("read-only guard: malformed read_only_mcp_servers %r — no MCP server allowed", raw)
    return frozenset()


def active_read_only_policy() -> Optional[ReadOnlyPolicy]:
    """The read-only policy in force for the current turn, or None (guard off).

    An explicit ``read_only_guard`` override wins; otherwise the policy derives from the
    unattended context plus the ``approvals.*_read_only`` config flag for that context.
    """
    explicit = _active_policy.get()
    if explicit is not None:
        return explicit
    context = _detect_unattended_context()
    if context is None:
        return None
    cfg = _approvals_config()
    key = _CONTEXT_CONFIG_KEYS[context]
    if key not in cfg:
        return None
    if not _flag_value(cfg.get(key)):
        return None
    return ReadOnlyPolicy(
        context=context,
        allowed_mcp_servers=_mcp_servers_value(cfg.get("read_only_mcp_servers")),
    )


def bind_read_only_policy(policy: Optional[ReadOnlyPolicy]):
    """Explicitly activate (or clear) the read-only policy for the current context.
    Returns an opaque token for unbind_read_only_policy (run starters / tests)."""
    return _active_policy.set(policy)


def unbind_read_only_policy(token) -> None:
    _active_policy.reset(token)


def read_only_stub_description(tool_name: str, context: str) -> str:
    """Schema-level refusal stub: when a read-only policy is active, effect-capable tools stay
    visible to the model but their description says they are blocked here — so the model gets
    clear feedback instead of an opaque 'unknown tool' (OpenBot refusalsFor pattern)."""
    return (
        f"[BLOCKED in this unattended read-only run ({context})] '{tool_name}' has side effects "
        "and is not available here. Calling it returns a refusal without executing. "
        "Use a read-only tool, or run this action in an interactive session."
    )


def policy_for_cron_job(job: dict) -> Optional[ReadOnlyPolicy]:
    """Per-job read-only flag (job['read_only']): absent/false -> None (global config still
    applies via detection); true -> cron policy with the configured MCP allowlist; a present
    but malformed value fails closed (ON), same contract as the config flags."""
    if not isinstance(job, dict) or "read_only" not in job:
        return None
    if not _flag_value(job.get("read_only")):
        return None
    cfg = _approvals_config()
    return ReadOnlyPolicy(
        context="cron",
        allowed_mcp_servers=frozenset(_mcp_servers_value(cfg.get("read_only_mcp_servers"))),
    )
