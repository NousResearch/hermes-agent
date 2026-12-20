"""Per-tool approval policy: ``approvals.tools`` maps tool names (fnmatch globs) to allow / ask / deny.

Enforced at both tool dispatch funnels (``agent.tool_executor._dispatch_authorized_once`` for the agent
loop, the innermost ``tools.calls._execute_tool`` dispatch for direct callers: execute_code RPC, connector
batches, Tool Search re-dispatch) on the FINAL arguments, after plugin ``modify`` hooks and
``tool_execution`` middleware.

Two invariants:

- An ask approval is bound to the exact invocation. The grant key carries a digest of the canonical
  arguments and the prompt shows the redacted arguments, so a session/always answer for
  ``send_message(to=alice)`` never covers ``send_message(to=bob)``.
- A policy that cannot be established blocks. A config.yaml that cannot be read, or that fails to parse with
  no last-known-good copy while its text could declare ``tools:``, an evaluator
  error, a non-mapping ``approvals`` / ``approvals.tools``, a blank or non-string key or an unknown verb
  refuses the call; only an absent or empty map means "no policy".
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
from typing import Any

from agent.redact import redact_approval_display
from approval.gate import _run_approval_gate
from approval import context as approval_context
from hermes_cli.config_read_errors import FailedConfigRead

logger = logging.getLogger(__name__)

_VERBS = ("allow", "ask", "deny")
_DISPLAY_ARGS_CHARS = 600


class ToolPolicyUnavailable(Exception):
    """``approvals.tools`` is configured but cannot be read or understood."""


def _policy_map() -> dict[str, str]:
    # The deny floor's read: a broken config.yaml keeps its last-known-good policy, and with none it fails
    # closed only when its text could declare ``tools:`` (or cannot be read), so an unrelated typo leaves
    # users without a policy working instead of blocking every tool.
    approvals = approval_context._get_approval_config()
    if isinstance(approvals, FailedConfigRead):
        error = approvals.read_error
        raise ToolPolicyUnavailable(f"config.yaml could not be read ({type(error).__name__}: {error})")
    if approvals is None:
        return {}
    if not isinstance(approvals, dict):
        raise ToolPolicyUnavailable(f"approvals must be a mapping, got {type(approvals).__name__}")
    raw = approvals.get("tools")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ToolPolicyUnavailable(f"approvals.tools must be a mapping of tool name -> allow/ask/deny, got {type(raw).__name__}")
    policy: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ToolPolicyUnavailable(f"approvals.tools key {key!r} is not a tool name or glob")
        verb = value.strip().lower() if isinstance(value, str) else value
        if verb not in _VERBS:
            raise ToolPolicyUnavailable(f"approvals.tools[{key!r}] = {value!r} is not one of allow/ask/deny")
        policy[key.strip().lower()] = verb
    return policy


def resolve_tool_policy(tool_name: str) -> str | None:
    """The verb for *tool_name*: an exact (case-insensitive) key beats globs; globs in declaration order."""
    policy = _policy_map()
    name = tool_name.lower()
    if name in policy:
        return policy[name]
    return next((verb for pattern, verb in policy.items() if fnmatch.fnmatchcase(name, pattern)), None)


def _invocation_digest(tool_name: str, args: Any) -> str:
    canonical = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _display_invocation(tool_name: str, args: Any) -> str:
    # Redact the whole serialization first: a cut through a secret leaves a fragment the patterns miss.
    shown = redact_approval_display(json.dumps(args, sort_keys=True, ensure_ascii=False, default=str), force=True)
    if len(shown) > _DISPLAY_ARGS_CHARS:
        shown = shown[:_DISPLAY_ARGS_CHARS] + f"… ({len(shown)} chars)"
    return f"{tool_name} {shown}"


def _unavailable_message(tool_name: str) -> str:
    # Generic on purpose: the reason (config values, exception text) goes to the log, never the model.
    return (f"BLOCKED: '{tool_name}' was not run because the per-tool approval policy (approvals.tools in "
            "config.yaml) could not be evaluated; call blocked. Do NOT retry; ask the user to check the policy "
            "(details are in the Hermes log).")


def _ask(tool_name: str, args: Any, approval_callback) -> str | None:
    description = f"approvals.tools: '{tool_name}' asks before every run"
    result = _run_approval_gate(
        pattern_key=f"tool_policy:{tool_name}:{_invocation_digest(tool_name, args)}",
        description=description, display_target=_display_invocation(tool_name, args),
        approval_callback=approval_callback, subject=f"Tool '{tool_name}' requires approval ({description})",
        advice="Find an alternative approach.", require_human=True,
        autoapprove_log_prefix=f"approvals.tools ask for '{tool_name}'",
        no_human_block_message=(f"BLOCKED: '{tool_name}' is set to 'ask' in approvals.tools and no user is "
                                "present to approve it. Do NOT retry; report that it needs the user's approval."),
    )
    if result.get("approved"):
        return None
    return result.get("message") or f"BLOCKED: '{tool_name}' was not approved (approvals.tools: ask)."


def _evaluate(tool_name: str, args: Any, approval_callback) -> str | None:
    try:
        verb = resolve_tool_policy(tool_name)
    except ToolPolicyUnavailable as exc:
        logger.warning("approvals.tools unusable for %r: %s", tool_name, exc)
        return _unavailable_message(tool_name)
    if verb is None or verb == "allow":
        return None
    if verb == "deny":
        return (f"BLOCKED: the '{tool_name}' tool is set to 'deny' in the user's per-tool approval policy "
                "(approvals.tools in config.yaml). It cannot be used, not even with --yolo or approvals.mode: off. "
                "Do NOT retry this tool.")
    return _ask(tool_name, args, approval_callback)


def tool_policy_block(tool_name: str, args: Any, approval_callback=None) -> str | None:
    """Block message for this call under ``approvals.tools``, or None when it may run.

    Fails closed: any fault while reading the policy or running the ask gate blocks the call, so a
    configured deny/ask never vanishes with the error at either dispatch funnel.
    """
    try:
        return _evaluate(tool_name, args, approval_callback)
    except Exception as exc:
        logger.warning("approvals.tools could not be evaluated for %r: %s", tool_name, exc, exc_info=True)
        return _unavailable_message(tool_name)
