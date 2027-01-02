"""One hook run: the callback ``invoke_hook()`` calls per firing, and the failure semantics that turn
a run of ``spawn.spawn_hook`` into the hook's contribution."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Callable, Optional

from agent.compaction.stubs import elide
from agent.shell_hooks.consent import _unapproved_change, allowlist_entry_for
from agent.shell_hooks.rewake import WAKE_EXIT_CODE, start, wake_output
from agent.shell_hooks.spawn import spawn_hook
from agent.shell_hooks.spec import _BLOCKING_EVENTS, _TOOL_EVENTS, MAX_TIMEOUT_SECONDS, ShellHookSpec
from agent.shell_hooks.wire import _DEFAULT_BLOCK_MESSAGE, _is_json_object, _is_unfinished_object, _parse_response, _serialize_payload

logger = logging.getLogger(__name__)

# Exit code that signals "block this action" independent of stdout (Claude Code / Cursor).
BLOCK_EXIT_CODE = 2

_STDERR_LOG_LIMIT = 400  # log lines only; the agent reads a block reason up to the tool-result limit


def _make_callback(spec: ShellHookSpec) -> Callable[..., Optional[dict[str, Any]]]:
    """Build the closure that ``invoke_hook()`` will call per firing."""
    approved = allowlist_entry_for(spec.event, spec.command)

    def _callback(**kwargs: Any) -> Optional[dict[str, Any]]:
        nonlocal approved
        from agent.safe_worker_policy import safe_worker_enabled
        from tools.context import host_feature_enabled

        # A hosted scope's events carry the tenant's payload; a shell hook is a process on this host.
        if safe_worker_enabled() or not host_feature_enabled("shell_hooks"):
            return None
        if spec.event in _TOOL_EVENTS and not spec.matches_tool(kwargs.get("tool_name")):
            return None
        # The approval covers the script bytes it saw (sha256 pinned in the allowlist): bytes changed
        # since, by an update, a pull or an edit, run only once approved again. Revoking is not approving:
        # while this process still has the hook wired, the last entry it had keeps refusing them.
        current = allowlist_entry_for(spec.event, spec.command)
        approved = current or approved
        if changed := _unapproved_change(spec, approved, saved=current is not None):
            return _fail_closed_block(spec, changed) if spec.fail_closed and spec.event in _BLOCKING_EVENTS else None
        if spec.async_rewake:  # never waits, never directs: the event goes on at once
            start(spec, getattr(_callback, "shell_hook_key", None), kwargs, _serialize_payload(spec.event, kwargs))
            return None
        return _evaluate_result(spec, spawn_hook(spec, _serialize_payload(spec.event, kwargs)))

    _callback.__name__ = _callback.__qualname__ = f"shell_hook[{spec.event}:{spec.command}]"
    return _callback


def _make_unapproved_callback(spec: ShellHookSpec) -> Callable[..., Optional[dict[str, Any]]]:
    """Stand-in for a ``fail_closed`` guard nobody approved for this profile: "block when the guard cannot
    run" holds for the guard that may not run too, so it blocks the calls the guard would judge and never
    runs the command. It never steps aside: a call that collected it before the approval has no guard to judge it."""
    def _callback(**kwargs: Any) -> Optional[dict[str, Any]]:
        from agent.safe_worker_policy import safe_worker_enabled
        from tools.context import host_feature_enabled

        if safe_worker_enabled() or not host_feature_enabled("shell_hooks"):
            return None
        if not spec.matches_tool(kwargs.get("tool_name")):
            return None
        return _fail_closed_block(spec, "it is not approved for this profile. Approve it at a `hermes` CLI prompt "
                                        "for this profile, or use --accept-hooks / hooks_auto_accept: true")

    _callback.__name__ = _callback.__qualname__ = f"shell_hook_unapproved[{spec.event}:{spec.command}]"
    return _callback


def _fail_closed_block(spec: ShellHookSpec, reason: str) -> dict[str, Any]:
    return {"action": "block", "message": f"hook {spec.command} failed closed: {reason}"}


def _evaluate_result(
    spec: ShellHookSpec, r: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Turn a :func:`spawn.spawn_hook` diagnostic dict into the hook's contribution.

    Single place that encodes the failure semantics:

    * spawn error / timeout — fail open (log + ``None``) unless the spec
      is ``fail_closed`` on a blocking-capable event, in which case a
      canonical block shape is returned;
    * exit code 2 on a blocking-capable event — block, with the message
      taken from stdout block JSON, then stderr, then a default
      (Claude-Code / Cursor compatible);
    * other non-zero exits — warn, then parse stdout normally; a
      ``fail_closed`` hook blocks if no directive was produced;
    * non-JSON / unparseable stdout on a ``fail_closed`` blocking hook —
      block instead of silently contributing nothing.

    Shared by the live callback path (:func:`_make_callback`) and the CLI
    test helper (:func:`run_once`) so ``hermes hooks test`` reflects
    production behaviour exactly.
    """
    blocking_event = spec.event in _BLOCKING_EVENTS
    fail_closed = spec.fail_closed and blocking_event
    if r["error"]:
        logger.warning("shell hook failed (event=%s command=%s): %s", spec.event, spec.command, r["error"])
    elif r["timed_out"]:
        logger.warning("shell hook timed out after %.2fs (event=%s command=%s)", r["elapsed_seconds"], spec.event, spec.command)
    if r["error"] or r["timed_out"]:
        return _fail_closed_block(spec, r["error"] or f"timed out after {spec.timeout}s") if fail_closed else None
    stderr = r["stderr"].strip()
    if stderr:
        logger.debug("shell hook stderr (event=%s command=%s): %s", spec.event, spec.command, stderr[:_STDERR_LOG_LIMIT])
    if r["returncode"] == BLOCK_EXIT_CODE and blocking_event:
        parsed = _parse_response(spec.event, r["stdout"])
        if isinstance(parsed, dict) and parsed.get("action") == "block":
            return parsed
        # health: allow PLC0415 -- 140 modules (the model-metadata stack) every hook registration would load
        from tools.results import DEFAULT_RESULT_SIZE_CHARS
        message = elide(stderr, DEFAULT_RESULT_SIZE_CHARS) or _DEFAULT_BLOCK_MESSAGE
        logger.info("shell hook exited %d — blocking (event=%s command=%s): %s", BLOCK_EXIT_CODE, spec.event, spec.command, message[:_STDERR_LOG_LIMIT])
        return {"action": "block", "message": message}
    # Other non-zero exits: still parse stdout so exit-code failures can carry a block directive.
    if r["returncode"] != 0:
        logger.warning("shell hook exited %d (event=%s command=%s); stderr=%s",
                       r["returncode"], spec.event, spec.command, stderr[:_STDERR_LOG_LIMIT])
    stdout = (r["stdout"] or "").strip()
    parsed = _parse_response(spec.event, stdout)
    if r.get("stdout_cut") and (blocking_event or spec.event == "pre_llm_call") and _is_unfinished_object(stdout):
        # The answer goes on past what is kept, so it may be a veto: never let it pass as "no directive".
        return {"action": "block", "message": f"hook {spec.command} answered with more JSON than Hermes keeps"}
    if parsed is None and fail_closed and r["returncode"] != 0:
        return _fail_closed_block(
            spec, f"hook exited {r['returncode']} with no directive",
        )

    if parsed is None and fail_closed and stdout and not _is_json_object(stdout):
        # The hook produced output we could not turn into a directive.
        # A fail-closed gate must not silently allow the action on
        # garbage output (e.g. a stack trace on stdout).
        return _fail_closed_block(spec, "unparseable stdout (expected a JSON object)")
    return parsed


def _run_failure(spec: ShellHookSpec, kwargs: dict[str, Any], r: dict[str, Any]) -> Optional[str]:
    """Why a finished :func:`run_once` counts as failed, or None. A nonzero exit is a failure unless it is an
    answer: exit 2 that blocks or wakes, or a directive on stdout, which :func:`_evaluate_result` still obeys.
    A tool call the matcher leaves out proves nothing: the hook never gets it."""
    code = r["returncode"]
    if not code or ("tool_name" in kwargs and not spec.matches_tool(kwargs["tool_name"])):
        return None
    if spec.async_rewake:
        answered = code == WAKE_EXIT_CODE
    else:
        answered = (code == BLOCK_EXIT_CODE and spec.event in _BLOCKING_EVENTS) or _parse_response(spec.event, r["stdout"] or "")
    return None if answered else f"was killed by signal {-code}" if code < 0 else f"exited with code {code}"


def run_once(spec: ShellHookSpec, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Fire one hook with a synthetic payload (``hermes hooks test`` / doctor) through the production path.
    An ``async_rewake`` hook runs in the foreground here, capped at the synchronous maximum, and reports
    the wake it would deliver. ``failure`` says why the run counts as failed, or is None."""
    if spec.async_rewake:
        result = spawn_hook(replace(spec, timeout=min(spec.timeout, MAX_TIMEOUT_SECONDS)), _serialize_payload(spec.event, kwargs))
        result["parsed"] = {"wake": wake_output(result) if result["returncode"] == WAKE_EXIT_CODE else None}
        result["failure"] = _run_failure(spec, kwargs, result)
        return result
    result = spawn_hook(spec, _serialize_payload(spec.event, kwargs))
    result["parsed"] = _evaluate_result(spec, result)
    result["failure"] = _run_failure(spec, kwargs, result)
    return result
