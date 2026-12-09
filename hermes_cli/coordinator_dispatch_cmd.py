"""``hermes coordinator-dispatch`` — the real CLI subprocess entry point for an
external relay (e.g. BigFlow's Factory bridge via
``HERMES_FACTORY_DISPATCH_COMMAND_PREFIX``).

This shares the exact fail-closed logic the agent-facing ``coordinator_dispatch``
tool uses (:func:`tools.coordinator_dispatch.coordinator_dispatch`) with no LLM,
chat session, or model provider anywhere in the path: it is a thin argv ->
function-call -> stdout bridge, so every marker/YAML/route/lock/SHA-256 check the
tool performs applies unchanged here too.
"""

from __future__ import annotations

import json

_BUSY_RC = 75


def cmd_coordinator_dispatch(args) -> int:
    """Run one configured coordinator route and print its JSON payload to stdout.

    Exit code contract (mirrors the tool's ``outcome``/``returncode`` fields,
    coherent with the busy-rc75 normalization BigFlow already relies on):

    * ``0`` — the route executed and the launcher exited 0 (``outcome: "executed"``).
    * ``75`` — the launcher's own lock was contended (``outcome: "busy"``).
    * otherwise — the launcher's own nonzero exit code when one is known
      (``outcome: "failed"``), else ``1`` for a dispatch-side failure before
      any launcher ran (bad/unknown route, missing or invalid dispatch-only
      marker, unparseable config, timeout, etc. — ``outcome: "error"``).
    """
    from tools.coordinator_dispatch import coordinator_dispatch

    payload_text = coordinator_dispatch(args.route, list(args.arg) if args.arg else [])
    print(payload_text)
    try:
        payload = json.loads(payload_text)
    except (TypeError, ValueError):
        return 1

    outcome = payload.get("outcome")
    if outcome == "executed":
        return 0
    if outcome == "busy":
        return _BUSY_RC

    returncode = payload.get("returncode")
    if isinstance(returncode, int) and returncode != _BUSY_RC:
        return returncode
    return 1
