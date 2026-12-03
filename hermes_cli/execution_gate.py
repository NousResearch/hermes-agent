"""Choose the finite execution path without bypassing the gateway owner."""
from __future__ import annotations

import re
import sys

from hermes_cli.gateway_client import GatewayClientError

# Deliberately recognize only literal, context-free replies. Not "reply only with
# the result of ...", file instructions, or arbitrary natural-language tasks.
_LITERAL = re.compile(r'\s*(?:reply|respond|say|output|return)\s+exactly\s+(?:[A-Za-z0-9_]{1,40}|"[^"\r\n]{1,80}")\s*[.!]?\s*', re.IGNORECASE)
_CONTEXT = ("resume", "continue_last", "skills", "worktree", "w", "image",
            "toolsets", "reasoning", "safe_mode", "ignore_user_config", "ignore_rules",
            "checkpoints", "accept_hooks", "pass_session_id", "source", "in_dir",
            "base_url", "api_key", "run_budget", "max_turns", "query", "query_file")


def select_execution_mode(args, *, environment_flags=()):
    requested = getattr(args, "execution_mode", "agent")
    if requested == "agent":
        return "agent"
    prompt = getattr(args, "oneshot", None)
    if (not isinstance(prompt, str) or not prompt.strip() or getattr(args, "tui", False) or getattr(args, "command", None) is not None
            or getattr(args, "output_format", "text") != "text"):
        raise GatewayClientError("Unsupported execution mode outside top-level --oneshot")
    if requested == "bounded":
        if getattr(args, "resume", None) or getattr(args, "continue_last", None):
            raise GatewayClientError("Unsupported bounded execution on a resumed session")
        raw = getattr(args, "toolsets", None) or ""
        names = [name.strip() for name in raw.split(",") if name.strip()]
        if not names or len(names) > 3 or any(name in {"all", "*", "hermes-cli", "delegate"} for name in names):
            raise GatewayClientError("Unsupported bounded execution without explicit narrow --toolsets")
        return "bounded"
    incompatible = any(getattr(args, name, None) is not None and getattr(args, name, None) is not False
                       for name in _CONTEXT) or bool(environment_flags)
    if incompatible or len(prompt) > 12000:
        if requested == "auto":
            return "agent"
        raise GatewayClientError("Unsupported direct execution with contextual options")
    if requested == "auto" and not _LITERAL.fullmatch(prompt):
        return "agent"
    return "direct"


async def execute_direct(client, snapshot, args, query):
    """Only the gateway sends inference. A lost reply is UNKNOWN, never retried."""
    from hermes_cli.oneshot import _write_usage_file

    path = getattr(args, "usage_file", None)
    try:
        result = await client.rpc("llm.oneshot", session_id=snapshot["session_id"],
                                  input=query, direct=True, _timeout=60)
    except (GatewayClientError, OSError, TimeoutError):
        _write_usage_file(path, {"completed": False, "failed": True, "cost_status": "unknown", "execution_mode": "direct"},
                          failure="direct_outcome_unknown")
        print("Direct execution failed or its outcome is unknown; no automatic retry.", file=sys.stderr)
        return 2
    result = result if isinstance(result, dict) else {}
    receipt = result.get("direct_receipt")
    receipt = receipt if isinstance(receipt, dict) else {}
    if receipt.get("status") == "unsupported" and receipt.get("api_calls") == 0 and args.execution_mode == "auto":
        return None
    success = receipt.get("status") == "completed" and isinstance(result.get("text"), str) and bool(result["text"].strip())
    _write_usage_file(path, {**receipt, "completed": success, "failed": not success,
                             "execution_mode": "direct", "session_id": snapshot.get("stored_session_id")},
                      failure=None if success else receipt.get("status", "invalid_receipt"))
    if success:
        print(result["text"])
        return 0
    print("Direct execution did not complete: " + str(receipt.get("status", "invalid_receipt")), file=sys.stderr)
    return 2
