"""Registry-facing sync handlers for MCP tools and utility tools (resources/prompts), plus the per-call recovery
ladder: trust gating, circuit breaker, auth (401) refresh, session-expired reconnect and dead-stdio respawn retry."""

import logging
import asyncio
import contextvars
import inspect
import json
import hashlib
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, AsyncIterator, Iterable
if TYPE_CHECKING:
    from tools.mcp.connection import MCPServerTask
from tools.mcp import events as _events
from tools.mcp import schema as _schema
from tools.mcp import transport as _transport
from tools.mcp.schema import _UTILITY_CAPABILITY_ATTRS, _build_utility_schemas, _normalize_name_filter, matches_name_filter
from tools.mcp.models import _key_name, _key_scope, _parse_boolish, _resolve_tool_timeout, mcp_server_enabled
import time
from contextlib import asynccontextmanager, nullcontext
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from approval.context import is_unattended_call
from hermes_platform import declaration
from tools.registry import invalidate_check_fn_cache, registry, tool_error
from utils.text import strip_unicode_tags, strip_unicode_tags_deep
from tools.context import capture_thread_callbacks, current_tool_progress
from tools.mcp.models import _exc_str, _sanitize_error, exact_mcp_identifier, mcp_field
from tools.mcp import runtime as _loop
from tools.mcp.models import (
    _AdmissionLapsed, _call_admission, _caller_policy_key, _check_call_admission, _foreign_admission,
    _resolve_server_key, _server_key)
from tools.mcp import sign_in as _sign_in
from tools.mcp.auth import flows as _oauth_flows
from tools.mcp.schema import (
    _MCP_HARD_RESULT_CAP_CHARS, _UndeliveredContent, _cache_mcp_audio_block, _cache_mcp_image_block,
    _mcp_result_with_native_images, _render_mcp_dropped_block_notice, _render_mcp_resource_block, _strip_reserved_meta_keys,
    _truncate_mcp_text_result)
from tools.mcp.errors import (
    _TOOL_CALL_REJECTIONS, _TOOL_CALL_STATUSES, _TOOL_CALL_WIRE, _auth_error_detail, _http_rejection_detail, _is_auth_error,
    _is_session_expired_error, _is_ts_session_gate_error, _iter_exception_nodes, _mcp_call_failed_message)
from tools.mcp.errors import liveness_for
from awareness.sender_checks import label_mcp_result
from tools.mcp.policy import (
    RetrySafety,
    _RefusedRetry,
    _StdioChildExited,
    _UndeliverableRead,
    _check_circuit_breaker,
    _ended_cell_refusal,
    _never_reached_server,
    _record_call_outcome,
    _result_is_error,
    _strike,
    _trust_gate_check,
    classify_retry_safety,
    read_only_call_active,
    read_only_refusal,
    reading_cell_active,
)

logger = logging.getLogger("tools.mcp.client")
from tools.mcp.models import get_runtime_store
_store = get_runtime_store()
from tools.mcp import models as _models
_MISSING = object()

declaration.on_change = invalidate_check_fn_cache

_NEEDS_REAUTH_MSG = (
    "MCP server '{s}' requires re-authentication.{detail} Run `hermes mcp login {s}` (or delete the tokens file under "
    "~/.hermes/mcp-tokens/ and restart). Do NOT retry this tool — ask the user to re-authenticate.")
# A server that served initialize/tools/list anonymously but 401s on tools/call (the MCP auth spec's
# runtime challenge): no OAuth is configured, so "re-authenticate" would mislead.
_NEEDS_SIGNIN_MSG = (
    "MCP server '{s}' accepted the connection anonymously but rejected this call with 401 — it requires "
    "sign-in. Run `hermes mcp login {s}` to set up OAuth for it. Do NOT retry this tool — ask the user to sign in.")
_BAD_TOKEN_MSG = (
    "MCP server '{s}' rejected this call with 401: the configured static headers (bearer token / API key) "
    "were refused. Do NOT retry this tool — ask the user to check the credential in `mcp_servers.{s}.headers`.")
_APP_TOKEN_MSG = (
    "MCP server '{s}' rejected this call with 401: the access token its app published was refused. Do NOT retry "
    "this tool — ask the user to restart the app (or reconnect it in Hermes), then try again.")
_AUTH_FAILURE_MSG_BY_SHAPE = {"anonymous": _NEEDS_SIGNIN_MSG, "headers": _BAD_TOKEN_MSG, "app": _APP_TOKEN_MSG}
_STDIO_NO_RESPAWN_MSG = (
    "MCP server '{s}' stdio subprocess had exited (this is not a timeout — the call never reached the server). A "
    "respawn was requested but no fresh session came back within {t:.0f}s. Wait a few seconds before retrying; if it "
    "keeps failing the server is not starting and needs the user.")
_STDIO_DIED_AGAIN_MSG = (
    "MCP server '{s}' respawned its stdio subprocess and it exited again immediately. The server is not starting "
    "cleanly — do NOT retry this tool; ask the user to check the server's command and its stderr log.")
_STDIO_OUTCOME_UNCERTAIN_MSG = (
    "MCP server '{s}' lost its stdio subprocess after the tool call began. The operation may have completed, so "
    "Hermes did not replay it. Do NOT retry automatically; inspect the external state first.")
_LOST_RESPONSE_OUTCOME_UNCERTAIN_MSG = (
    "This write-capable call to MCP server '{s}' was sent, but its answer was lost or did not arrive before the "
    "timeout, so the outcome is UNKNOWN — the operation may or may not have taken effect server-side. It was NOT "
    "automatically retried to avoid a duplicate side effect. Verify whether the operation took effect (e.g. with "
    "a read-only tool) before re-invoking it.")

_RETRY_OUTCOME_UNCERTAIN_MSG = (
    "This write-capable call to MCP server '{s}' was sent again after a recovery, but its answer was lost or did "
    "not arrive before the timeout, so the outcome is UNKNOWN — the operation may or may not have taken effect server-side. It was "
    "NOT retried again to avoid a duplicate side effect. Verify whether the operation took effect (e.g. with a "
    "read-only tool) before re-invoking it.")

_SESSION_OUTCOME_UNCERTAIN_MSG = (
    "The MCP transport session to '{s}' expired while this write-capable call was in flight, so the outcome is "
    "UNKNOWN — the operation may or may not have taken effect server-side. It was NOT automatically retried to "
    "avoid a duplicate side effect. The connection has {state}. Verify whether the operation took effect (e.g. "
    "with a read-only tool) before re-invoking it.")


def _acquire_call_server(server_name: str, tool_timeout: float):
    """``(server, None)`` when a call may be dispatched, else ``(None, error)``. No session: a
    reconnect may be completing, so wait briefly before a breaker strike; still down -> ask the
    server task to rebuild (probing a dead transport would re-arm the breaker forever)."""
    from tools.mcp import manager as _discovery  # health: allow PLC0415 -- avoid handlers<->manager cycle
    not_connected = tool_error(f"MCP server '{server_name}' is not connected")
    from tools.mcp.errors import unavailable_details
    details = unavailable_details(server_name)
    if details is not None:
        decl, current, sentence = details
        not_connected = tool_error(
            sentence,
            server=server_name,
            state=current.state,
            app={
                "name": decl.name,
                "version": current.availability.version,
                "path": current.availability.path,
            },
            user_action=current.user_action,
            retry=current.retry,
        )
    server = _discovery._get_connected_server_for_call(server_name)
    wait = min(5.0, float(tool_timeout or 5.0))
    if server is not None and server.session is None and _loop._can_proactively_wake(server):
        _loop._wake_if_disconnected(server)
    if server and (server.session or _loop._wait_for_server_session_ready(server, timeout=wait)):
        return server, None
    _models._bump_server_error(server_name)
    if server and (
        getattr(server, "_in_connect_attempt", False) is True
        or (_loop._can_proactively_wake(server) and _loop._wake_if_disconnected(server))
    ):
        return None, tool_error(f"MCP server '{server_name}' transport is down; reconnect requested. Do NOT retry this "
                                f"tool immediately — give it a few seconds to come back.")
    return None, not_connected


def _mcp_loop_running() -> bool:
    return _store.loop is not None and _store.loop.is_running()


def _lookup_reconnectable_server(server_name: str, require_loop: bool = False):
    """The registered server object when it can be signalled to reconnect, else None.
    With *require_loop*, also None unless the MCP loop is running (nothing to wait on)."""
    from tools.mcp.models import _resolve_server_key
    with _store.lock:
        srv = _store.servers.get(_resolve_server_key(server_name))
    ok = srv is not None and hasattr(srv, "_reconnect_event") and (_mcp_loop_running() or not require_loop)
    return srv if ok else None


@dataclass(frozen=True)
class _FinalAttempt:
    """A recoverer's answer when its retry raised: stop recovering and report THIS attempt's failure,
    whose exception and recorded HTTP rejection belong together (the first attempt's may be another kind).
    ``message`` replaces the generic failure text when the outcome is not uncertain."""

    exc: BaseException
    message: Optional[str] = None


@dataclass(frozen=True)
class _AttemptWire:
    """What the wire showed for ONE attempt's tools/call, from Hermes's own HTTP client (``http``): ``sent``
    once the connection took the whole request body, ``status`` the last HTTP status at response headers
    (before any body read), ``answered`` once the response carried the JSON-RPC result or error
    (``errors._AnswerWatch``). stdio has no such view: ``sent`` is only "the call was dispatched"."""

    http: bool
    sent: bool
    status: Optional[int] = None
    answered: bool = False


def _attempt_wire(server: Any, statuses: dict, marks: dict, dispatched: dict) -> _AttemptWire:
    """The latest attempt's wire facts: HTTP hooks when the server speaks HTTP, else the dispatch flag.
    One tools/call id per attempt, so the latest entry is this attempt's request."""
    is_http = getattr(server, "_is_http", None)
    if not (callable(is_http) and is_http() is True):
        return _AttemptWire(http=False, sent=bool(dispatched.get("this_attempt")))
    mark = next(reversed(marks.values()), None) if marks else None
    return _AttemptWire(http=True, sent=bool(mark and mark.get("sent")),
                        status=next(reversed(statuses.values()), None) if statuses else None,
                        answered=bool(mark and mark.get("answered")))


# The SDK's own end-of-stream closure (``mcp.shared.jsonrpc_dispatcher``): CONNECTION_CLOSED with this
# message wakes a waiter whose transport ended. Literals, like errors._TS_SESSION_GATE_CODE, so this module
# does not import the optional SDK; a server's own -32000 carries its own words.
_CONNECTION_CLOSED = -32000
_SDK_CLOSED_MESSAGE = "Connection closed"


def _sdk_closed_stream(exc: BaseException) -> bool:
    return any(getattr(err := getattr(node, "error", None), "code", None) == _CONNECTION_CLOSED
               and getattr(err, "message", None) == _SDK_CLOSED_MESSAGE
               for node in _iter_exception_nodes(exc))


def _answer_lost(exc: BaseException, wire: Optional[_AttemptWire]) -> bool:
    """The final attempt's request reached the server and no answer came back, so a write may have run.

    Over HTTP one positive rule, the SDK's: the answer is a JSON-RPC result or error the server sent for
    this request (on its POST, on a GET resuming its stream, or on the legacy transport's GET, matched as
    the SDK matches it; ``errors._AnswerWatch``), or a 3xx/4xx status, which refuses the request before
    any answer. A request fully sent without either is lost, however it ended: a clean end of stream
    after heartbeats, a cut-off body, the loop's timeout, the SDK's synthesized -32000 closure, or a
    5xx with no JSON-RPC error (a gateway's 502/503/504 after it forwarded the request). Not sent, or
    never reached the server (auth, admission): not lost. stdio has no wire view; there the loop's own
    timeout after dispatch, or the SDK's closure when the child's output ended, counts."""
    if wire is None or not wire.sent or _never_reached_server(exc):
        return False
    if wire.http:
        return not wire.answered and not (wire.status is not None and 300 <= wire.status < 500)
    return isinstance(exc, TimeoutError) or _sdk_closed_stream(exc)


def _retry_once(server_name: str, retry_call, op_description: str, what: str):
    """Re-run ``retry_call`` after a recovery step. Returns the result when the RPC completed
    (an application error is still the tool's real answer, and still a breaker strike per #10447);
    ``_FinalAttempt`` when the retry raised (``_dispatch`` reports that attempt)."""
    try:
        result = retry_call()
    except Exception as retry_exc:
        logger.warning("MCP %s/%s retry after %s failed: %s", server_name, op_description, what, retry_exc)
        return _FinalAttempt(retry_exc)
    return _record_call_outcome(server_name, result)


def _handle_auth_error_and_retry(server_name: str, exc: BaseException, retry_call, op_description: str, *,
                                 swallowed_401: Callable[[], bool] = lambda: False):
    """OAuth recovery + one retry; None when *exc* is not an auth error. ``handle_401`` decides
    viability; if viable, signal a reconnect (fresh credentials), wait ready, retry once. Any
    failure returns the structured ``needs_reauth`` error so the model stops refreshing.
    *swallowed_401* answers whether the wire saw a 401 for this call that the SDK folded into *exc*."""
    if not _is_auth_error(exc) and not swallowed_401():
        return None
    from tools.mcp.auth.coordinator import get_manager
    try:
        recovered = _loop._run_on_mcp_loop(lambda: get_manager().handle_401(server_name, None), timeout=10)
    except Exception as rec_exc:
        logger.warning("MCP OAuth '%s': recovery attempt failed: %s", server_name, rec_exc)
        recovered = False
    srv = _lookup_reconnectable_server(server_name)
    # Refresh failed, but this caller can sign in: reconnect for it and wait out the sign-in.
    sign_in = not recovered and srv is not None and _sign_in.caller_can_sign_in(srv)
    if recovered or sign_in:
        what = f"{op_description} after OAuth recovery"
        timeout = _sign_in.sign_in_wait(srv) if sign_in else 15
        ready = srv is not None and _sign_in.wait_for_sign_in(server_name, srv, what, lambda: _loop._signal_reconnect_and_wait(
            server_name, srv, op_description=what, timeout=timeout, stop_on_failure=sign_in))
        if ready:
            _models._reset_server_error(server_name)
    if recovered or (sign_in and ready):
        result = _retry_once(server_name, retry_call, op_description, "auth recovery")
        if not isinstance(result, _FinalAttempt) or not (_is_auth_error(result.exc) or swallowed_401()):
            return result  # an answer, or a retry that failed otherwise (403, 429, 5xx...): report it
    msg = _AUTH_FAILURE_MSG_BY_SHAPE.get(_http_auth_shape(server_name), _NEEDS_REAUTH_MSG)
    return _strike(server_name, msg.format(s=server_name, detail=_auth_error_detail(exc)),
                   needs_reauth=True, server=server_name)


def _claim_tool_call_status(statuses: dict, code: int) -> bool:
    """True (once) when one of this call's own ``tools/call`` requests ENDED on *code*.

    Only removes matching *code* entries so sibling recoverers (e.g. 401 vs 404) on the same
    call cannot wipe each other's request-local evidence.
    """
    matched = [rid for rid, status in statuses.items() if status == code]
    for rid in matched:
        statuses.pop(rid, None)
    return bool(matched)


def _claim_tool_call_401(statuses: dict) -> bool:
    return _claim_tool_call_status(statuses, 401)


def _claim_tool_call_404(statuses: dict) -> bool:
    return _claim_tool_call_status(statuses, 404)


def _http_auth_shape(server_name: str) -> Optional[str]:
    """How a registered HTTP server authenticates: ``"oauth"``, ``"app"`` (bearer read from its app's runtime
    file at connect), ``"headers"`` (static bearer/API key) or ``"anonymous"`` (url only — a 401 is a first
    sign-in request, not an expired credential); None when the server is unknown or not HTTP."""
    with _store.lock:
        srv = _store.servers.get(_resolve_server_key(server_name))
    config = getattr(srv, "_config", None)
    if not isinstance(config, dict) or not config.get("url"):
        return None
    if getattr(srv, "_auth_type", "") == "oauth":
        return "oauth"
    if liveness_for(server_name).kind == "server_json":
        return "app"
    return "headers" if config.get("headers") else "anonymous"


def _handle_session_expired_and_retry(server_name: str, exc: BaseException, retry_call, op_description: str,
                                      *, call_may_have_side_effects: bool = False,
                                      swallowed_404: Callable[[], bool] = lambda: False):
    """Transport reconnect + one retry on session expiry; None to fall through. Skips
    ``handle_401``: the token is valid, only the server-side session is stale.

    Unlike :func:`_handle_auth_error_and_retry`, this does **not** call the OAuth manager's ``handle_401`` —
    the access token is still valid, only the server-side session state is stale. Setting
    ``_reconnect_event`` causes the server task's lifecycle loop to tear down the current
    ``streamablehttp_client`` + ``ClientSession`` and rebuild them, reusing the existing OAuth provider
    instance. See #13383.

    At-most-once for writes: a session-expired shape can be synthesized by a proxy AFTER the upstream
    executed the request, and the transport errors this classifier also matches (``ClosedResourceError``,
    broken pipe) routinely fire mid-response. With ``call_may_have_side_effects`` the transport is still
    healed but the call is never re-run; the model gets an ``outcome_uncertain`` error instead (same
    contract as the mid-call stdio death path). Callers pass True unless the tool is positively read-only.
    """
    http_404 = (
        getattr(getattr(exc, "error", None), "code", None) in (404, -32601, -32603)
        and swallowed_404()
    )
    expired = http_404 or _is_session_expired_error(exc)
    session_gate = not expired and _is_ts_session_gate_error(exc)
    if not (expired or session_gate):
        return None
    srv = _lookup_reconnectable_server(server_name, require_loop=True)
    if session_gate and not (srv is not None and srv._is_http()):
        return None
    if call_may_have_side_effects:
        reconnected = srv is not None and _loop._signal_reconnect_and_wait(
            server_name,
            srv,
            op_description=f"{op_description} (write, no auto-retry)",
            timeout=15,
            stop_on_failure=True,
        )
        if reconnected:
            _models._reset_server_error(server_name)
        else:
            _models._bump_server_error(server_name)
        logger.warning("MCP server '%s': %s failed with a session-expired/transport error after the request may "
                       "have been dispatched; NOT auto-retrying a write-capable tool (reconnect %s).",
                       server_name, op_description, "succeeded" if reconnected else "failed")
        return tool_error(_SESSION_OUTCOME_UNCERTAIN_MSG.format(
            s=server_name, state="been re-established" if reconnected else "not recovered yet"),
            outcome_uncertain=True, server=server_name)
    if srv is None:
        return None
    logger.info("MCP server '%s': %s failed with session-expired error (%s); signalling transport reconnect "
                "and retrying once.", server_name, op_description, exc)
    if not _loop._signal_reconnect_and_wait(server_name, srv, op_description=op_description, timeout=15):
        logger.warning("MCP server '%s': reconnect did not ready within 15s after session-expired error; "
                       "falling through to error response.", server_name)
        return None
    return _retry_once(server_name, retry_call, op_description, "session reconnect")


def _handle_stdio_child_exited_and_retry(server_name: str, exc: Exception, retry_call, op_description: str):
    """Respawn a dead stdio child; retry once only when it was dead before dispatch.

    A mid-call exit is ambiguous: the server may have applied a side effect before its
    response pipe disappeared. Reconnect for future calls but never replay that operation.
    None means this is not our error. This function never spawns itself: it sets
    ``_reconnect_event`` and waits, so spawn frequency stays governed by ``run()``'s rapid-drop
    budget. A pre-dispatch retry whose child dies again reports and stops.

    Why retrying here cannot hot-cycle respawns: this function never spawns anything. It sets
    ``_reconnect_event`` (one signal, same as before) and waits for the server task to publish a fresh
    session. Spawn frequency stays governed entirely by ``run()``'s rapid-drop budget, which parks a
    transport that keeps dropping without proving healthy (#62212).
    """
    if not isinstance(exc, _StdioChildExited):
        return None
    pre_dispatch = classify_retry_safety(server_name, "", exc=exc) is RetrySafety.PRE_DISPATCH
    reconnected = False
    srv = _lookup_reconnectable_server(server_name)
    if srv is not None:
        action = "respawning and retrying once" if pre_dispatch else "reconnecting without replay"
        logger.info("MCP server '%s': %s found the stdio subprocess dead (%s); %s.",
                    server_name, op_description, exc, action)
        if _mcp_loop_running():
            reconnected = _loop._signal_reconnect_and_wait(
                server_name, srv, op_description=op_description, timeout=_models._STDIO_RESPAWN_WAIT_SEC)
        else:
            _loop._signal_reconnect(srv)
    if not pre_dispatch:
        return _strike(
            server_name,
            _STDIO_OUTCOME_UNCERTAIN_MSG.format(s=server_name),
            outcome_uncertain=True,
        )
    if not reconnected:
        return _strike(server_name, _STDIO_NO_RESPAWN_MSG.format(s=server_name, t=_models._STDIO_RESPAWN_WAIT_SEC))
    try:
        return _record_call_outcome(server_name, retry_call())
    except _StdioChildExited as retry_exc:
        logger.warning("MCP server '%s': %s stdio subprocess exited again right after respawn (%s); not retrying "
                       "further.", server_name, op_description, retry_exc)
        if retry_exc.in_flight:
            return _strike(
                server_name,
                _STDIO_OUTCOME_UNCERTAIN_MSG.format(s=server_name),
                outcome_uncertain=True,
            )
        return _strike(server_name, _STDIO_DIED_AGAIN_MSG.format(s=server_name))
    except Exception as retry_exc:
        logger.warning("MCP %s/%s retry after stdio respawn failed: %s", server_name, op_description, retry_exc)
        # ``_dispatch`` decides this attempt like any final one: a write the respawned child took and
        # never answered (the loop's timeout, the SDK's closure) is uncertain; anything else keeps this text.
        return _FinalAttempt(retry_exc, _sanitize_error(
            f"MCP call failed after respawning the stdio subprocess for '{server_name}': "
            f"{type(retry_exc).__name__}: {_exc_str(retry_exc)}"))


def _close_unscheduled(made: list) -> None:
    """Close the attempt coroutine a guard created but never ran: the loop closed the guard
    before its first step (scheduling failed, cancelled first), so nothing else touches it."""
    for inner, guard, started in made:
        if not started and inspect.getcoroutinestate(guard) == inspect.CORO_CLOSED:
            inner.close()


def _run_admitted(server_name: str, server: Any, call, tool_timeout: float):
    """Run coroutine function *call* on the MCP loop. On another profile's connection the current
    profile was admitted under one identity: compared on the loop right before the RPC starts, so
    an owner reconnect with other resolved inputs never serves this profile's call (#133722). A
    mismatch drops the adoption; the next discovery pass re-adopts on a match or connects this
    profile's own server."""
    admission = _foreign_admission(server_name, server)
    if admission is None:
        return _loop._run_on_mcp_loop(call, timeout=tool_timeout)
    key, admitted = admission
    lapsed: list = []
    made: list = []

    def factory():
        inner = call()
        started: list = []

        async def guarded():
            started.append(True)
            if admitted is None or getattr(server, "_resolved_identity", None) != admitted:
                inner.close()
                lapsed.append(key)
                return None
            token = _call_admission.set(admitted)
            try:
                return await inner
            except _AdmissionLapsed:
                lapsed.append(key)
                return None
            finally:
                _call_admission.reset(token)
        guard = guarded()
        made.append((inner, guard, started))
        return guard

    try:
        result = _loop._run_on_mcp_loop(factory, timeout=tool_timeout)
    except BaseException:
        _close_unscheduled(made)
        raise
    if not lapsed:
        return result
    # health: allow PLC0415 -- registration imports this module at its top: a module-level import is a cycle
    adopter_scope = _models._effective_caller_scope()
    if adopter_scope is not None and _detach_lapsed_adoption(key, adopter_scope, admitted):
        logger.warning("MCP server '%s': the shared connection this profile adopted now runs with "
                       "another identity; detached, the next discovery re-evaluates it", server_name)
    return _RefusedRetry(tool_error(
        f"MCP server '{server_name}': the connection this profile shared with another profile "
        f"reconnected with different credentials, so the call was NOT run. This profile connects "
        f"its own on the next MCP refresh."))


def _dispatch(server_name: str, server: Any, op: str, call, tool_timeout: float, recoverers,
              on_final_failure: Callable[[BaseException], None], record_outcome: bool = False,
              rejections: Optional[dict] = None, call_may_have_side_effects: bool = False,
              wire: Callable[[], Optional[_AttemptWire]] = lambda: None) -> str:
    """Mark the call started on *server* (doubles may lack ``mark_tool_call``), run coroutine function *call*
    on the MCP loop and, on failure, walk ``recoverers`` (``(server_name, exc, retry_call, op) -> Optional[str]``,
    None = not its kind; order matters). Unrecovered exceptions go through ``on_final_failure`` and become the
    generic call-failed error. ``record_outcome`` applies breaker bookkeeping to the FIRST attempt only."""
    if callable(getattr(server, "mark_tool_call", None)):
        server.mark_tool_call()

    def call_once():
        return _run_admitted(server_name, server, call, tool_timeout)

    try:
        result = call_once()
        return _record_call_outcome(server_name, result) if record_outcome else result
    except InterruptedError:
        return tool_error("MCP call interrupted: user sent a new message")
    except Exception as exc:
        final = exc  # the failure reported: the last attempt's (each attempt resets ``rejections``)
        final_message = None
        for recover in recoverers:
            recovered = recover(server_name, exc, call_once, op)
            if isinstance(recovered, _FinalAttempt):
                # One recovery per call: the retry's own failure is the answer. Handing it to the next
                # recoverer would re-send a call the server refused (403, 429) or, for a write, report it
                # as an uncertain outcome.
                final = recovered.exc
                final_message = recovered.message
                break
            if recovered is not None:
                return recovered
        on_final_failure(final)
        rejection = next(reversed(rejections.values()), None) if rejections else None
        evidence = wire()  # the final attempt's: each attempt resets it, with ``rejections``
        # The status comes from the headers when the body never arrived (a stalled 403 still has one).
        status = rejection.get("status") if rejection else (
            evidence.status if evidence is not None and (evidence.status or 0) >= 400 else None)
        if call_may_have_side_effects and _answer_lost(final, evidence):
            # The write went out and its answer was lost or never came in time: the outcome is unknown, so
            # say so (as for a session expiry on a write) instead of a plain failure inviting a replay.
            msg = _LOST_RESPONSE_OUTCOME_UNCERTAIN_MSG if final is exc else _RETRY_OUTCOME_UNCERTAIN_MSG
            return tool_error(msg.format(s=server_name), outcome_uncertain=True, server=server_name,
                              **({"http_status": status} if status else {}))  # e.g. a gateway's 504
        # The final attempt's recorded status rides as data, whatever body shape the server sent (an
        # opaque -32603 or a parsed JSON-RPC error), so a caller can class it (an auth or access refusal
        # is not an outage) without reading the text; the text keeps the opaque-only detail rule.
        return tool_error(final_message or _mcp_call_failed_message(final, rejection),
                          **({"http_status": status} if status else {}))


@asynccontextmanager
async def _track_inflight_rpc(server: Any, server_name: str, op: str, *, retry_safe: bool = True):
    """Register the running RPC so teardown can fail it fast. A deliberate teardown
    (``_reconnecting`` set first) turns the cancel into a retryable RuntimeError; external
    cancels propagate unchanged. Doubles without ``_inflight_tasks`` skip tracking.

    Every user-visible request family wraps its RPC in this context (#48069 salvage). If a deliberate
    reconnect/shutdown teardown cancels the task (``_fail_inflight_calls`` sets ``_reconnecting`` first),
    the cancel is converted into a clean retryable RuntimeError instead of a raw CancelledError; external
    cancels (caller timeout, user interrupt) propagate unchanged. ``retry_safe=False`` (a write-capable
    ``tools/call``) words the error as outcome-uncertain instead of inviting a replay.
    """
    inflight, task = getattr(server, "_inflight_tasks", None), asyncio.current_task()
    reasons = getattr(server, "_teardown_reasons", None)
    tracked = task is not None and inflight is not None
    if tracked:
        inflight.add(task)
    try:
        yield
    except asyncio.CancelledError:
        reason = reasons.pop(task, None) if (task is not None and isinstance(reasons, dict)) else None
        if reason is None and getattr(server, "_reconnecting", False):
            reason = "reconnect"
        if reason == "shutdown":
            advice = ("the server is shutting down" if retry_safe else
                      "the server is shutting down and the request may already have been dispatched; "
                      "verify its effect before re-invoking")
            raise RuntimeError(f"MCP {op} on '{server_name}' was aborted by a shutdown teardown; {advice}") from None
        if reason is not None:
            advice = ("retry the request on the rebuilt session" if retry_safe else
                      "the request may already have been dispatched, so verify its effect before re-invoking")
            raise RuntimeError(f"MCP {op} on '{server_name}' was aborted by a {reason} teardown; {advice}") from None
        raise
    finally:
        if tracked:
            inflight.discard(task)
        if task is not None and isinstance(reasons, dict):
            reasons.pop(task, None)


# Same cap as the MCP Python SDK's own driver (mcp.client._input_required.DEFAULT_INPUT_REQUIRED_MAX_ROUNDS).
_MAX_INPUT_REQUIRED_ROUNDS = 10


async def _answer_input_requests(session, server_name: str, tool_name: str, requests: dict, rounds: int):
    """Responses for one ``InputRequiredResult``, or None for a state-only round (after a short, growing
    pause, as the SDK driver does). One request at a time: the elicitation handler holds a single caller
    context per server. An ``ErrorData`` answer (input this client refuses or does not support) cannot
    be sent back as an input response, so the call stops there."""
    from mcp.client.session import ClientRequestContext  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from mcp.types import ErrorData  # health: allow PLC0415 -- keep mcp SDK lazy on startup

    if not requests:
        await asyncio.sleep(0.05 * min(rounds, 5))
        return None
    logger.debug("MCP server '%s' requested input for '%s' (round %d): %s",
                 server_name, tool_name, rounds, sorted(requests))
    responses = {}
    for key, request in requests.items():
        ctx = ClientRequestContext(session=session, request_id=key, meta=getattr(request.params, "meta", None))
        answer = await session.dispatch_input_request(ctx, request)
        if isinstance(answer, ErrorData):
            raise RuntimeError(f"MCP server '{server_name}' requested input for '{tool_name}' that this "
                               f"client does not provide ({answer.message}); the server returned no result")
        responses[key] = answer
    return responses


async def _call_tool_answering_input(session, server_name: str, tool_name: str, args: dict, extra: dict):
    """``session.call_tool`` that completes SEP-2322 ``InputRequiredResult`` round-trips (MCP 2026-07-28,
    e.g. a server asking the user to approve the call). Embedded requests run through the session's own sampling/
    elicitation/roots callbacks (``dispatch_input_request``, the table the handshake-era server->client path
    uses), so the user gets the same form, and ``elicitation.enabled: false`` and unattended declines hold.
    The call is re-sent with identical arguments plus the answers and the server's opaque ``request_state``,
    echoed unchanged and never kept past this call: a reconnect replays the call from scratch. Answers go
    only to the server, never to the log or the model."""
    responses, state, rounds = None, None, 0
    while True:
        result = await session.call_tool(tool_name, arguments=args, input_responses=responses,
                                         request_state=state, allow_input_required=True, **extra)
        if getattr(result, "result_type", None) != "input_required":
            return result
        if rounds == _MAX_INPUT_REQUIRED_ROUNDS:
            raise RuntimeError(f"MCP server '{server_name}' still required input for '{tool_name}' after "
                               f"{rounds} answered rounds; stopped without a result")
        rounds += 1
        responses = await _answer_input_requests(session, server_name, tool_name, result.input_requests or {}, rounds)
        state = result.request_state


async def _call_tool_racing_stdio_death(server, server_name: str, tool_name: str, args: dict, progress_callback=None):
    """``session.call_tool`` that fails fast when the stdio child is/gets dead: pre-call (a dead
    child must not hold the slot for the full timeout) and mid-call (race against
    ``_watch_stdio_children``). Both raise :class:`_StdioChildExited` for the respawn path, which
    owns the reconnect signal; only pre-call failure is safe to replay. callable()/``is True``
    because MagicMock attributes are truthy."""
    _stdio_dead = getattr(server, "_stdio_children_dead", None)
    if callable(_stdio_dead) and _stdio_dead() is True:
        raise _StdioChildExited(
            f"MCP stdio subprocess for '{server_name}' had already exited when the call was dispatched",
            in_flight=False,
        )
    # A progress callback makes the SDK send ``_meta.progressToken``, the spec's opt-in for
    # ``notifications/progress``; without one the server must stay silent.
    extra = {"progress_callback": progress_callback} if progress_callback is not None else {}
    _call_coro = _call_tool_answering_input(server.session, server_name, tool_name, args, extra)
    _watch_children = getattr(server, "_watch_stdio_children", None)
    if not inspect.iscoroutinefunction(_watch_children):
        return await _call_coro
    rpc_task = asyncio.ensure_future(_call_coro)
    watch_task = asyncio.ensure_future(_watch_children())
    try:
        done, _pending = await asyncio.wait({rpc_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
        if watch_task in done and not rpc_task.done():
            rpc_task.cancel()
            raise _StdioChildExited(
                f"MCP stdio subprocess for '{server_name}' exited mid-call",
                in_flight=True,
            )
        try:
            return await rpc_task
        except Exception as exc:
            _is_http = getattr(server, "_is_http", None)
            if callable(_is_http) and _is_http() is False and _is_session_expired_error(exc):
                raise _StdioChildExited(
                    f"MCP stdio subprocess for '{server_name}' closed its transport mid-call",
                    in_flight=True,
                ) from exc
            raise
    finally:
        watch_task.cancel()
        if not rpc_task.done():
            rpc_task.cancel()
        await asyncio.gather(rpc_task, watch_task, return_exceptions=True)


def _error_result_text(result) -> str:
    """Concatenated text of an ``isError`` result's blocks (EmbeddedResource error payloads
    carry text under ``.resource.text``)."""
    texts = (getattr(b, "text", None) or getattr(getattr(b, "resource", None), "text", None) for b in (result.content or []))
    return "".join(strip_unicode_tags(str(t)) for t in texts if t)


def _render_content_blocks(result, server_name: str) -> tuple[str, int, list[str], list[str]]:
    """Text passes through; image/audio blocks are cached (MEDIA: tags); resource blocks are
    materialized rather than silently dropped; unsupported blocks become an inline drop notice
    (kimi-code#3227). Returns ``(text, usable_parts, image_paths, undelivered)``: ``usable_parts`` counts REAL
    rendered blocks (whitespace-only text and drop notices excluded) for the structuredContent
    arbitration; ``image_paths`` are the files THIS call's image blocks were cached to — never
    parsed back out of the text, where a server-written ``MEDIA:`` line could name any local file;
    ``undelivered`` describes each block whose content did not make it into the text or a file."""
    parts: list[str] = []
    usable_parts = 0
    image_paths: list[str] = []
    undelivered: list[str] = []
    for block in (result.content or []):
        if getattr(block, "text", None):
            parts.append(strip_unicode_tags(block.text))
            if block.text.strip():
                usable_parts += 1
            continue
        image = _cache_mcp_image_block(block)
        if image.startswith("MEDIA:"):
            image_paths.append(image[len("MEDIA:"):])
        rendered = image or _cache_mcp_audio_block(block) or _render_mcp_resource_block(block, server_name)
        if rendered:
            parts.append(rendered)
            usable_parts += 1
            if isinstance(rendered, _UndeliveredContent):
                undelivered.append(rendered)
            continue
        block_type = getattr(block, "type", None) or type(block).__name__
        if block_type in {"text", "resource", "audio", "image"}:
            logger.debug("MCP %s: content block type %r rendered empty", server_name, block_type)
            if getattr(block, "data", None):  # media that was not decoded or cached: the model gets no marker
                undelivered.append(f"[MCP {block_type} block could not be decoded or cached]")
        else:
            logger.warning("MCP %s: dropping unsupported content block type %r", server_name, block_type)
            parts.append(_render_mcp_dropped_block_notice(block, block_type))
            undelivered.append(parts[-1])
    return "\n".join(parts), usable_parts, image_paths, undelivered


def _structured_json_len(structured: object) -> int:
    """Length of ``structuredContent`` as JSON; 0 when absent or not serializable (kept as sent)."""
    try:
        return len(json.dumps(structured, ensure_ascii=False, default=str)) if structured is not None else 0
    except (TypeError, ValueError):
        return 0


def _capped_structured_content(structured):
    """``structuredContent`` (or None); over the hard cap it degrades to the head+tail
    truncated JSON string (multi-MB JSON flood guard)."""
    if _structured_json_len(structured) <= _MCP_HARD_RESULT_CAP_CHARS:
        return structured
    return _truncate_mcp_text_result(json.dumps(structured, ensure_ascii=False, default=str))


def _script_read_failure(text: str, structured: object, undelivered: list[str]) -> Optional[str]:
    """A script read gets the whole value or fails. It reads ``structuredContent`` when the tool sent one,
    else the text; the model's view of either may be cut to the cap, or carry a marker where a block's
    content was dropped, which a script would take for the data. None when the value is whole."""
    size = _structured_json_len(structured) if structured is not None else len(text)
    if size > _MCP_HARD_RESULT_CAP_CHARS:
        return _UndeliverableRead(tool_error(
            f"MCP tool result is too large for a script read ({size:,} characters; the limit is "
            f"{_MCP_HARD_RESULT_CAP_CHARS:,}). Ask the tool for less (filters, paging) and read again."))
    if structured is None and undelivered:
        return _UndeliverableRead(tool_error(_sanitize_error(
            f"MCP tool result is incomplete, so the script read failed: {undelivered[0]}")))
    return None


def _content_dual_emits_structured(result, structured) -> bool:
    """True when some text block is ``structuredContent`` serialized as JSON — the spec's
    backwards-compat dual-emit ("a tool that returns structured content SHOULD also return the
    serialized JSON in a TextContent block"). Compared as parsed JSON so whitespace, indent, key
    order and ``ensure_ascii`` escaping do not matter; checked per block because the spec puts the
    copy in *a* block and a server may add a status line next to it. Deterministic equality, not a
    richness heuristic: a prose summary or a reorganised rendering fails it and keeps its
    ``structuredContent`` (#115430)."""
    return any(_text_is_value(text, structured) for text in _text_blocks(result))


def _text_blocks(result) -> list[str]:
    return [text for text in (getattr(block, "text", None) for block in (result.content or [])) if text]


def _collapse_sdk_wrapped_copy(result, text_result: str, structured, usable_parts: int):
    """Model view only: ``(text, structured)`` with the Python SDK's wrapper copy collapsed.

    The SDK (``MCPServer``, FastMCP) must return an object, so a ``str``/``int``/``list`` result
    travels as ``{"result": value}`` while ``content`` carries the bare value — one block, or one
    block per list item. The model needs it once. Per-item blocks rejoin as ambiguous newline text
    (``[1, "1"]`` -> ``"1\n1"``), so a list arrives as ONE JSON copy of the value instead. Plugins
    (``ctx.call_mcp``) never come here: their ``structuredContent`` is the typed value they parse."""
    if not (isinstance(structured, dict) and structured.keys() == {"result"}):
        return text_result, structured
    value, texts = structured["result"], _text_blocks(result)
    if any(_text_is_value(text, value) for text in texts):
        return text_result, None
    if (isinstance(value, list) and len(texts) == len(value) == usable_parts
            and all(map(_text_is_value, texts, value))):
        return _truncate_mcp_text_result(json.dumps(value, ensure_ascii=False)), None
    return text_result, structured


def _text_is_value(text: str, value) -> bool:
    """True when one text block is *value*: verbatim for a string, else its JSON. A string is also
    tried as JSON because the SDK serializes non-``str`` returns such as ``bytes`` into ``content``
    (``'"abc"'``) while ``structuredContent`` holds the bare ``"abc"``."""
    if isinstance(value, str) and text == value:
        return True
    try:
        return _json_type_stable_equal(json.loads(text), value)
    except (TypeError, ValueError):
        return False


def _json_type_stable_equal(left, right) -> bool:
    """``==`` without Python's bool/int coercion (``1 == True``): a false match here drops
    ``structuredContent`` the text does not carry, while a false miss only keeps a duplicate."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_type_stable_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_type_stable_equal, left, right))
    return type(left) is type(right) and left == right


def _render_call_tool_result(result, server_name: str, image_paths: Optional[list[str]] = None, *,
                             for_model: bool = False, keep_structured: bool = False) -> str:
    """Pure: ``CallToolResult`` -> handler JSON (``image_paths``, when given, receives the files this
    call's image blocks were cached to). ``content`` and ``structuredContent`` are both
    forwarded, except that a ``structuredContent`` whose JSON also sits verbatim in a text block
    (the spec's backwards-compat dual-emit; compared as parsed JSON) is dropped, because that copy
    would reach the model twice (kimi-code#3234). ``keep_structured`` (a script's read-only call, which
    reads the data rather than showing it to a model) keeps it as sent, the SDK's ``{"result": v}``
    wrapper included, even on the registry's ``for_model`` path: next to other text the copy is not a
    usable value on its own, and never cut: a script read whose value is over the hard cap, or whose
    text stands in for dropped content, fails instead (``_script_read_failure``).
    Any other usable text — a status line, a prose summary, a reorganised rendering — keeps ``structuredContent`` alongside it (#115430): the
    earlier "content wins whenever it rendered anything" rule irreversibly lost servers whose
    data lived only in ``structuredContent``, while the residual duplicate for a faithful
    reorganisation costs only tokens, so data-preservation wins. No richness or size heuristic is
    used. ``structuredContent`` fills ``result`` when the blocks rendered effectively empty
    (structuredContent-only servers); ``_meta`` minus reserved keys is always surfaced."""
    if mcp_field(result, "is_error", "isError", False):
        return tool_error(_sanitize_error(_truncate_mcp_text_result(_error_result_text(result) or "MCP tool returned an error")))
    text_result, usable_parts, cached_images, undelivered = _render_content_blocks(result, server_name)
    if image_paths is not None:
        image_paths.extend(cached_images)
    structured = mcp_field(result, "structured_content", "structuredContent")
    if keep_structured and (failure := _script_read_failure(text_result, structured, undelivered)) is not None:
        return failure
    text_result, structured = _truncate_mcp_text_result(text_result), _capped_structured_content(structured)
    meta = _strip_reserved_meta_keys(mcp_field(result, "meta", "meta"))
    if structured is not None and usable_parts > 0:
        if isinstance(structured, str) or (
                not keep_structured and _content_dual_emits_structured(result, structured)):
            structured = None
        elif for_model and not keep_structured:
            text_result, structured = _collapse_sdk_wrapped_copy(result, text_result, structured, usable_parts)
    if structured is None and meta is None:
        return json.dumps({"result": text_result}, ensure_ascii=False)
    payload: dict[str, Any] = {"result": text_result} if text_result else {}
    if structured is not None:
        payload["structuredContent" if text_result else "result"] = structured
    if meta is not None:
        payload["_meta"] = meta
    payload.setdefault("result", text_result)
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps({"result": text_result}, ensure_ascii=False)


@asynccontextmanager
async def _tool_call_scope(server, parallel: bool, turn_callbacks: tuple, script_read: bool = False,
                           attended: bool = False):
    """Keep admission behind discovery, but release the RPC lock for safe HTTP calls.

    Sampling has server-wide tool-loop state and elicitation reads single-slot caller
    context/callbacks. Neither can safely serve overlapping calls. Check the actual
    transport on every attempt: a URL can use explicit or latched legacy SSE. ``script_read``
    is held for this call only, so both callbacks refuse a script read's requests and serve an
    ordinary call's, whatever else is open on the server. An ``attended`` read's elicitation is served too.
    """
    # A call's own OAuth flow asks only a caller who could be asked to sign in to this server.
    with nullcontext() if _sign_in.caller_may_be_asked(server) else _oauth_flows.suppress_interactive_oauth():
        async with _tool_call_lock(server, parallel, turn_callbacks, script_read, attended):
            yield


@asynccontextmanager
async def _tool_call_lock(server, parallel: bool, turn_callbacks: tuple, script_read: bool, attended: bool):
    async with server._rpc_lock:
        shared = (parallel and server._is_http() is True
                  and server._config.get("transport") != "sse" and not server._sse_fallback
                  and server._elicitation is None and server._sampling is None)
        if not shared:
            server._pending_call_context = contextvars.copy_context()
            server._pending_call_callbacks = turn_callbacks
            server._pending_call_script_read = script_read
            server._pending_call_attended_read = script_read and attended
            try:
                yield
            finally:
                server._pending_call_context = None
                server._pending_call_callbacks = ()
                server._pending_call_script_read = None
                server._pending_call_attended_read = False
            return
    yield


@asynccontextmanager
async def _ordinary_rpc_scope(server: "MCPServerTask") -> AsyncIterator[None]:
    """The RPC lock for a utility request. A script read never runs one, so the server's sampling and
    elicitation requests during it are answered as usual even while a script read waits its turn."""
    async with server._rpc_lock:
        server._pending_call_script_read = False
        try:
            yield
        finally:
            server._pending_call_script_read = None


def _make_tool_handler(server_name: str, tool_name: str, tool_timeout: float, *, native_images: bool = False):
    """Sync handler (``handler(args_dict, **kwargs)``) calling an MCP tool via the background loop. Always a JSON
    string, except with ``native_images`` (the registry handler the agent loop dispatches): a result carrying
    images then becomes the ``_multimodal`` envelope when the active route takes images in tool results.
    Direct callers (plugins' ``ctx.call_mcp``) keep the string contract, the ``MEDIA:`` paths and the SDK's
    ``structuredContent`` wrapper, which only the model view collapses."""
    op = f"tools/call {tool_name}"

    def _handler(args: dict, **kwargs) -> Any:
        if (refusal := read_only_refusal(server_name, tool_name, trust_only=True)) is not None:
            return refusal
        booked: list = []
        error = _trust_gate_check(server_name, tool_name, booked, args)
        if error is not None:
            return error
        server, error = None, _check_circuit_breaker(server_name)
        if error is None:
            server, error = _acquire_call_server(server_name, tool_timeout)
        if server is None or (error := read_only_refusal(server_name, tool_name)) is not None:
            for charge in booked:
                charge.refund()
            return error
        read_only = classify_retry_safety(server_name, tool_name) is RetrySafety.SAFE_READ_ONLY
        read_only_only = read_only_call_active()  # captured here: _call runs in the MCP loop's context
        cell_active = reading_cell_active()
        attended = not is_unattended_call()
        with _store.lock:
            parallel = _caller_policy_key(server_name) in _store.parallel_safe
        image_paths: list[str] = []
        report = current_tool_progress()

        async def _on_progress(progress, total, message):
            if report is not None:
                report(progress, total, message)

        turn_callbacks = capture_thread_callbacks()

        statuses: dict = {}
        rejections: dict = {}
        wire_marks: dict = {}
        dispatched = {"this_attempt": False}
        reached_server = False

        async def _call():
            nonlocal reached_server
            statuses.clear()
            rejections.clear()
            wire_marks.clear()
            dispatched["this_attempt"] = False
            _TOOL_CALL_STATUSES.set(statuses)
            _TOOL_CALL_REJECTIONS.set(rejections)
            _TOOL_CALL_WIRE.set(wire_marks)
            async with _tool_call_scope(server, parallel, turn_callbacks, read_only_only, attended), _track_inflight_rpc(
                    server, server_name, op, retry_safe=read_only):
                _check_call_admission(server)
                # Every attempt, retries too: a recovery rebuilds the session and refreshes the hints.
                if (refused := read_only_refusal(server_name, tool_name, active=read_only_only)) is not None:
                    return _RefusedRetry(refused)  # a local refusal: no breaker strike, never sent
                # The connect and the RPC lock can outlast a script read's cell: then this attempt is not sent.
                if cell_active is not None and (
                        ended := _ended_cell_refusal(server_name, tool_name, active=cell_active)) is not None:
                    return _RefusedRetry(ended)
                prev_reached = reached_server
                reached_server = dispatched["this_attempt"] = True
                try:
                    result = await _call_tool_racing_stdio_death(
                        server, server_name, tool_name, args, _on_progress if report is not None else None)
                except Exception as exc:
                    if _never_reached_server(exc) or 401 in statuses.values():
                        reached_server = prev_reached
                    raise
            if getattr(server, "_mark_session_proven", None) is not None:
                server._mark_session_proven()
            image_paths.clear()
            return _render_call_tool_result(result, server_name, image_paths, for_model=native_images,
                                            keep_structured=read_only_only)

        def _on_failure(exc):
            _models._bump_server_error(server_name)
            rejection = next(reversed(rejections.values()), None) if rejections else None
            logger.error("MCP tool %s/%s call failed: %s%s", server_name, tool_name, exc,
                         _http_rejection_detail(exc, rejection))

        session_expired = partial(
            _handle_session_expired_and_retry,
            call_may_have_side_effects=not read_only,
            swallowed_404=partial(_claim_tool_call_404, statuses),
        )
        auth = partial(_handle_auth_error_and_retry,
                       swallowed_401=partial(_claim_tool_call_401, statuses))
        try:
            text = _dispatch(
                server_name, server, op, _call, tool_timeout,
                (_handle_stdio_child_exited_and_retry, auth, session_expired),
                _on_failure, record_outcome=True, rejections=rejections, call_may_have_side_effects=not read_only,
                wire=partial(_attempt_wire, server, statuses, wire_marks, dispatched))
        finally:
            if not reached_server:
                for charge in booked:
                    charge.refund()
        if read_only:  # a watched mail server's read says which senders are who they claim
            text = label_mcp_result(server_name, tool_name, text)
        return _mcp_result_with_native_images(text, image_paths) if native_images and not _result_is_error(text) else text
    return _handler


def _make_utility_handler(op: str, log_label: str, rpc, render, required: Optional[str] = None):
    """``(server_name, tool_timeout) -> sync handler`` for one utility tool: ``rpc(session, args,
    server_name)`` awaited under ``_rpc_lock``, ``render(result, server_name)`` -> JSON-able
    payload, ``required`` validated before any transport work."""
    def _factory(server_name: str, tool_timeout: float):
        def _handler(args: dict, **kwargs) -> str:
            from tools.mcp import manager as _discovery  # health: allow PLC0415 -- avoid handlers<->manager cycle
            server = _discovery._get_connected_server_for_call(server_name)
            if not server or not server.session:
                return tool_error(f"MCP server '{server_name}' is not connected")
            if required and not args.get(required):
                return tool_error(f"Missing required parameter '{required}'")

            statuses: dict = {}
            rejections: dict = {}

            async def _call():
                statuses.clear()
                rejections.clear()
                _TOOL_CALL_STATUSES.set(statuses)
                _TOOL_CALL_REJECTIONS.set(rejections)
                async with _ordinary_rpc_scope(server):
                    _check_call_admission(server)
                    result = await rpc(server.session, args, server_name)
                return json.dumps(render(result, server_name), ensure_ascii=False)
            auth = partial(_handle_auth_error_and_retry, swallowed_401=partial(_claim_tool_call_401, statuses))
            session_expired = partial(_handle_session_expired_and_retry, swallowed_404=partial(_claim_tool_call_404, statuses))

            def _on_failure(exc):
                rejection = next(reversed(rejections.values()), None) if rejections else None
                logger.error("MCP %s/%s failed: %s%s", server_name, log_label, exc,
                             _http_rejection_detail(exc, rejection))

            return _dispatch(
                server_name, server, op, _call, tool_timeout,
                (auth, session_expired), _on_failure, rejections=rejections)
        return _handler
    return _factory


def _pick(obj, *specs) -> dict:
    """``{out_key: value}`` for each ``(out_key, attr[, truthy])`` present on *obj* (presence check so SDK models
    and stubs behave alike; ``truthy`` also skips falsy). Key order = spec order."""
    entry = {}
    for out_key, attr, *truthy in specs:
        value = getattr(obj, attr, _MISSING)
        if value is not _MISSING and (value or not (truthy and truthy[0])):
            entry[out_key] = value
    return entry


def _render_resource_list(all_resources, server_name: str) -> dict:
    resources = []
    for r in all_resources:
        entry = _pick(r, ("uri", "uri"), ("name", "name"), ("description", "description", True))
        if "uri" in entry:
            entry["uri"] = str(entry["uri"])
        mime = mcp_field(r, "mime_type", "mimeType")
        if mime:
            entry["mimeType"] = str(mime)
        entry = strip_unicode_tags_deep(entry)
        if "uri" in entry:
            entry["uri"] = exact_mcp_identifier(str(r.uri), "resource uri")
        resources.append(entry)
    return {"resources": resources}


def _render_read_resource(result, server_name: str) -> dict:
    parts: list[str] = []
    for block in getattr(result, "contents", []):
        if getattr(block, "text", None) is not None:
            parts.append(strip_unicode_tags(block.text))
        elif getattr(block, "blob", None) is not None:
            rendered = _render_mcp_resource_block(SimpleNamespace(type="resource", resource=block), server_name)
            parts.append(rendered or f"[binary data, {len(block.blob)} bytes]")
    return {"result": "\n".join(parts)}


def _render_prompt_list(all_prompts, server_name: str) -> dict:
    prompts = []
    for p in all_prompts:
        entry = {**_pick(p, ("name", "name")), **strip_unicode_tags_deep(_pick(p, ("description", "description", True)))}
        if "name" in entry:
            exact_mcp_identifier(entry["name"], "prompt name")
        if getattr(p, "arguments", None):
            entry["arguments"] = [{"name": exact_mcp_identifier(a.name, f"prompt {p.name!r} argument name"),
                                   **strip_unicode_tags_deep(_pick(a, ("description", "description", True), ("required", "required")))}
                                  for a in p.arguments]
        prompts.append(entry)
    return {"prompts": prompts}


def _render_get_prompt(result, server_name: str) -> dict:
    from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->handlers cycle
    messages = []
    for msg in getattr(result, "messages", []):
        entry = _pick(msg, ("role", "role"))
        if hasattr(msg, "content"):
            entry["content"] = strip_unicode_tags(msg.content.text if hasattr(msg.content, "text") else str(msg.content))
        messages.append(strip_unicode_tags_deep(entry))
    return {"messages": messages, **strip_unicode_tags_deep(_pick(result, ("description", "description", True)))}


def _paginate(list_method, items_attr: str, server_name: str):
    from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->handlers cycle

    return _conn._paginate_full_list(list_method, items_attr, server_name)


_make_list_resources_handler = _make_utility_handler(
    "resources/list", "list_resources",
    lambda session, args, sn: _paginate(session.list_resources, "resources", sn), _render_resource_list)
_make_read_resource_handler = _make_utility_handler(
    "resources/read", "read_resource",
    lambda session, args, sn: session.read_resource(args["uri"]), _render_read_resource, required="uri")
_make_list_prompts_handler = _make_utility_handler(
    "prompts/list", "list_prompts",
    lambda session, args, sn: _paginate(session.list_prompts, "prompts", sn), _render_prompt_list)
_make_get_prompt_handler = _make_utility_handler(
    "prompts/get", "get_prompt",
    lambda session, args, sn: session.get_prompt(args["name"], arguments=args.get("arguments", {})),
    _render_get_prompt, required="name")


def _make_check_fn(server_name: str):
    """Connection-alive check; lazy (schema-cache registered) servers count as available.

    When the server's owner registered an application declaration (`requires.app`), the
    application must also be present on this host, or the tools are not offered even while a
    stale connection lingers. With no declaration registered the check is the connection check
    alone. Returns a plain bool: the registry caches ``bool(fn())``.
    """
    from tools.mcp.models import _resolve_server_key

    def _connected() -> bool:
        with _store.lock:
            key = _resolve_server_key(server_name)
            server = _store.servers.get(key)
            return ((server is not None and (server.session is not None or server._is_recycled_stdio()))
                    or key in _store.lazy_configs)

    def _check() -> bool:
        if not _connected():
            return False
        return _declared_app_offerable(server_name)
    return _check


def _declared_app_offerable(server_name: str) -> bool:
    """True unless the registered declaration is unavailable on this host. Called only for a
    connected server, so a reachable loopback port outranks the interactive-session rule."""
    from hermes_platform import declaration
    from hermes_platform.resolver.availability import availability

    decl = declaration.lookup(server_name)
    if decl is None:
        return True
    return bool(availability(decl).offerable)

_SCOPE_REFRESH_LOCKS = tuple(threading.RLock() for _ in range(16))

_UTILITY_ORIGIN_PREFIX = "generated utility "
# ``(server_name, tool_timeout)`` -> the registry handler, ``handler(args, **kwargs) -> str``.
_HandlerFactory = Callable[[str, float], Callable[..., str]]


def _refused_in_read_only_calls(op: str, factory: _HandlerFactory) -> _HandlerFactory:
    """Utility tools carry no readOnlyHint of their own (``subscribe_event`` writes), so a read-only-only
    call never runs one, whatever a same-named native tool declared: refused before any connect."""
    def _gated_factory(server_name: str, tool_timeout: float) -> Callable[..., str]:
        handler = factory(server_name, tool_timeout)

        def _gated(args: dict[str, Any], **kwargs: Any) -> str:
            if (refusal := read_only_refusal(server_name, op, utility=True)) is not None:
                return refusal
            return handler(args, **kwargs)
        return _gated
    return _gated_factory


_UTILITY_HANDLER_FACTORIES = {op: _refused_in_read_only_calls(op, factory) for op, factory in {
    "list_resources": _make_list_resources_handler, "read_resource": _make_read_resource_handler,
    "list_prompts": _make_list_prompts_handler, "get_prompt": _make_get_prompt_handler,
    "list_event_types": _events._make_list_event_types_handler, "subscribe_event": _events._make_subscribe_event_handler,
    "unsubscribe_event": _events._make_unsubscribe_event_handler}.items()}


def _normalize_server_trust(value: Any) -> str:
    """Config ``trust`` -> tier. None -> ``full`` (compat default); unrecognized -> ``untrusted`` (fail closed)."""
    if value is None:
        return _models._TRUST_FULL
    text = str(value).strip().lower()
    if text in (_models._TRUST_FULL, _models._TRUST_UNTRUSTED):
        return text
    logger.warning("MCP trust: unrecognized trust value %r — treating as 'untrusted' (valid values: full, untrusted)",
                   value)
    return _models._TRUST_UNTRUSTED


def _annotation_read_only_hint(mcp_tool: Any) -> bool:
    """True only when annotations (SDK object or cache dict) carry an exact ``True`` read-only hint;
    unknown = write-capable. mcp 2.x exposes the attribute as ``read_only_hint`` (camelCase is only a
    serialization alias), so reading camelCase alone gated every read on an untrusted server."""
    annotations = getattr(mcp_tool, "annotations", None)
    if isinstance(annotations, dict):
        hint = annotations.get("readOnlyHint", annotations.get("read_only_hint"))
    else:
        hint = mcp_field(annotations, "read_only_hint", "readOnlyHint")
    return hint is True


def _record_cost_policy(server_name: str, config: dict, key) -> None:
    """Declared ``tool_costs``/``spend_limit`` for *key*. Load-time validation already dropped malformed
    entries (``_filter_suspicious_mcp_servers``); a direct caller's bad table still fails loudly. Caller holds
    ``_store.lock``."""
    from tools.mcp.policy import config_cost_policy
    policy = config_cost_policy(server_name, config)
    if policy is None:
        _store.cost_policies.pop(key, None)
    else:
        _store.cost_policies[key] = policy


def _record_tool_trust_metadata(server_name: str, config: dict, tools: list[Any], key=None) -> None:
    """Capture per-server trust and per-tool readOnlyHint at discovery — the security boundary: the call-time gate
    classifies from data we control, never re-read server-supplied state. *key* is the connection (default: the
    registering profile's own); the ``trust`` policy is recorded under it for the profile that owns it — an
    adopting profile records its own policy in ``_record_scope_trust``."""
    with _store.lock:
        if key is None:
            key = _server_key(server_name)
        _store.trust_levels[key] = _normalize_server_trust((config or {}).get("trust"))
        _record_cost_policy(server_name, config, key)
        _store.tool_read_only_hints[key] = {
            t.name: _annotation_read_only_hint(t) for t in tools if getattr(t, "name", None)
        }


def _warn_unknown_cost_keys(server_name: str, key, tool_names: list[str]) -> None:
    """Live discovery only: the schema cache omits tools the user's include/exclude filter dropped, so a valid
    cost for a filtered tool would read as unknown there."""
    from tools.mcp.policy import unknown_cost_keys
    if unknown := unknown_cost_keys(_store.cost_policies.get(key), tool_names):
        logger.warning("MCP server '%s': tool_costs names %s, which the server does not offer, so those calls "
                       "carry no cost and no spend limit. Use the server's own tool names (without Hermes' "
                       "'mcp_%s_' prefix).", server_name, unknown, server_name)


def _record_scope_trust(server_name: str, config: dict, scope: str) -> None:
    """``trust`` (and the cost policy) is the CONSUMING profile's policy, never the connection's: an
    ``untrusted`` profile that adopts a ``full`` profile's live connection must still be asked before every
    write-capable call."""
    with _store.lock:
        key = _server_key(server_name, scope, current=False)
        _store.trust_levels[key] = _normalize_server_trust((config or {}).get("trust"))
        _record_cost_policy(server_name, config, key)


def _track_mcp_tool_server(tool_name: str, server_name: str) -> None:
    """Remember the exact raw MCP server that registered *tool_name*."""
    with _store.lock:
        _store.tool_server_names[tool_name] = server_name


def _forget_mcp_tool_server(tool_name: str) -> None:
    """Forget MCP server provenance for a deregistered tool."""
    with _store.lock:
        _store.tool_server_names.pop(tool_name, None)


def _server_key_for_task(server) -> object:
    """Connection key of a live ``MCPServerTask`` (teardown runs on the MCP loop without the
    discovering profile's context, so the key is found by identity, never re-derived)."""
    with _store.lock:
        for key, live in _store.servers.items():
            if live is server:
                return key
    return _server_key(server.name)


def _deregister_mcp_tool_all_scopes(server, tool_name: str) -> None:
    """Deregister one server tool from every profile overlay that owns it. *server* is the
    live task or a connection key."""
    from tools.registry import registry

    key = server if isinstance(server, (str, tuple)) else _server_key_for_task(server)
    with _store.lock:
        scopes = set(_store.tool_scopes.get(key, ()))
        if not scopes:
            scopes = {_models._server_registry_scope(key)}
    for scope in scopes:
        registry.deregister(tool_name, scope=scope)
    _forget_mcp_tool_server(tool_name)
    _restore_server_toolset_alias(key)


def _restore_server_toolset_alias(key) -> None:
    """Keep the process-global alias while any profile still owns tools of a server with this
    name — including another profile's same-named connection (the alias is per NAME; the
    registry deregister dropped it after checking only one scope)."""
    from tools.registry import registry

    server_name = _key_name(key)
    with _store.lock:
        owned = [(server, set(_store.tool_scopes.get(k, ())))
                 for k, server in _store.servers.items() if _key_name(k) == server_name]
    if any(
        registry.snapshot_registration(tool_name, scope=scope) is not None
        for server, scopes in owned for scope in scopes
        for tool_name in getattr(server, "_registered_tool_names", ())
    ):
        registry.register_toolset_alias(server_name, f"mcp-{server_name}")


def _remove_server_scope(key, scope: Optional[str]) -> None:
    """Remove one profile's MCP overlay for a shared live connection."""
    from tools.registry import registry

    server_name = _key_name(key)
    for tool_name in registry.get_tool_names_for_toolset(f"mcp-{server_name}"):
        registry.deregister(tool_name, scope=scope)
    with _store.lock:
        scopes = set(_store.tool_scopes.get(key, ()))
        scopes.discard(scope)
        if scopes:
            _store.tool_scopes[key] = scopes
        else:
            _store.tool_scopes.pop(key, None)
        admitted = _store.adopted_identities.get(key)
        if admitted is not None:
            admitted.pop(scope, None)
            if not admitted:
                _store.adopted_identities.pop(key, None)
        _store.trust_levels.pop(_server_key(server_name, scope, current=False), None)
        _store.cost_policies.pop(_server_key(server_name, scope, current=False), None)
        srv = _store.servers.get(key)
        adopter_tools = getattr(srv, "_adopter_tool_names", None)
        if isinstance(adopter_tools, dict) and scope is not None:
            adopter_tools.pop(scope, None)
    _restore_server_toolset_alias(key)


def _detach_lapsed_adoption(key, scope: Optional[str], admitted: str | None) -> bool:
    """Drop *scope*'s adoption of *key* after a dispatch saw the connection's identity differ from
    *admitted*, unless discovery re-judged it meanwhile: re-admitted under a new digest, already
    detached, or this scope now has its own connection for the name (the overlay cleanup is by
    name and would strip that connection's tools). Serialized with reconciliation."""
    own = _server_key(_key_name(key), scope, current=False)
    with _SCOPE_REFRESH_LOCKS[hash(scope) % len(_SCOPE_REFRESH_LOCKS)]:
        with _store.lock:
            current = (scope in _store.tool_scopes.get(key, ())
                       and _store.adopted_identities.get(key, {}).get(scope) == admitted
                       and own not in _store.servers and own not in _store.lazy_configs
                       and own not in _store.connecting)
        if current:
            _remove_server_scope(key, scope)
    return current


def _select_utility_schemas(server_name: str, server: "MCPServerTask", config: dict) -> list[dict]:
    """Utility schemas allowed by config (``tools.resources``/``tools.prompts``) and advertised
    capabilities. ``initialize_result.capabilities`` is the truth (sub-object non-None iff the
    family is served); without it fall back to the legacy session-method check, which never
    filters anything since ClientSession defines all four methods."""
    tools_filter = config.get("tools") or {}
    enabled = {f: _parse_boolish(tools_filter.get(f), default=True) for f in ("resources", "prompts")}
    advertised = getattr(getattr(server, "initialize_result", None), "capabilities", None)

    def _skip_reason(handler_key: str) -> Optional[str]:
        family = _UTILITY_CAPABILITY_ATTRS[handler_key]
        if family == "events":  # opt-in: the SDK drops the server's ``events`` capability
            return None if _events.events_enabled(config) else "events not enabled"
        if not enabled[family]:
            return f"{family} disabled"
        if advertised is not None:
            if getattr(advertised, family, None) is None:
                return f"server does not advertise '{family}' capability"
            return None
        return None if hasattr(server.session, handler_key) else f"session lacks {handler_key}"
    selected: list[dict] = []
    for entry in _build_utility_schemas(server_name):
        reason = _skip_reason(entry["handler_key"])
        if reason:
            logger.debug("MCP server '%s': skipping utility '%s' (%s)", server_name, entry["handler_key"], reason)
        else:
            selected.append(entry)
    return selected


def _existing_tool_names() -> list[str]:
    """Tool names for all connected servers plus lazy (cache-registered) servers, whose tools live only in the registry."""
    scope = _models._mcp_registry_scope()
    if scope is not None:
        from tools.registry import registry

        with _store.lock:
            server_names = [
                _key_name(key) for key in _store.servers
                if _models._server_visible_in_scope(key, scope)
            ]
            server_names.extend(
                _key_name(key) for key in _store.lazy_tool_names
                if key not in _store.servers and _models._server_visible_in_scope(key, scope)
            )
        return sorted({
            tool_name
            for server_name in server_names
            for tool_name in registry.get_tool_names_for_toolset(f"mcp-{server_name}")
        })

    names: list[str] = []
    for server in _store.servers.values():
        names.extend(server._registered_tool_names if hasattr(server, "_registered_tool_names")
                     else (_schema._convert_mcp_schema(server.name, t)["name"] for t in server._tools))
    with _store.lock:
        names.extend(n for key, tool_names in _store.lazy_tool_names.items()
                     if key not in _store.servers for n in tool_names)
    return names


def _make_tool_filter(name: str, config: dict) -> Callable[[str], bool]:
    """Include/exclude predicate for a server's tool names: ``tools.include`` is a whitelist (``[]`` = register
    nothing), ``tools.exclude`` a blacklist; entries are exact names or fnmatch globs; include wins over exclude."""
    tools_filter = config.get("tools") or {}
    include_raw = tools_filter.get("include")
    include_set = _normalize_name_filter(include_raw, f"mcp_servers.{name}.tools.include")
    exclude_set = _normalize_name_filter(tools_filter.get("exclude"), f"mcp_servers.{name}.tools.exclude")
    if isinstance(include_raw, (str, list, tuple, set)):
        return lambda tool_name: matches_name_filter(tool_name, include_set)
    return lambda tool_name: not (exclude_set and matches_name_filter(tool_name, exclude_set))


def _cached_tools(raws: Iterable[Any]) -> list[SimpleNamespace]:
    """Schema-cache rows -> stand-ins for MCP Tool objects; rows that are not dicts or lack a name
    are dropped. Missing or non-dict ``annotations`` (older cache files) fail closed to write-capable."""
    return [SimpleNamespace(name=raw["name"], description=raw.get("description") or "",
                            inputSchema=raw["inputSchema"] if isinstance(raw.get("inputSchema"), dict) else {},
                            annotations=raw["annotations"] if isinstance(raw.get("annotations"), dict) else None)
            for raw in raws if isinstance(raw, dict) and raw.get("name")]


@dataclass
class _Candidate:
    """One registration attempt (native tool or generated utility); ``origin`` is the provenance text in diagnostics."""

    registry_name: str
    origin: str
    schema: dict
    handler: Callable

    @property
    def is_utility(self) -> bool:
        return self.origin.startswith(_UTILITY_ORIGIN_PREFIX)


def _tool_candidates(name: str, tools: Iterable[Any], should_register: Callable[[str], bool],
                     tool_timeout) -> list[_Candidate]:
    """Native tools (live SDK objects or cache stand-ins) -> candidates. The injection scan runs on
    BOTH paths: the cache file is user-writable JSON."""
    out: list[_Candidate] = []
    for t in tools:
        if not should_register(t.name):
            logger.debug("MCP server '%s': skipping tool '%s' (filtered by config)", name, t.name)
            continue
        _schema._scan_mcp_description(name, t.name, t.description or "")
        schema = _schema._convert_mcp_schema(name, t)
        handler = _make_tool_handler(name, t.name, tool_timeout, native_images=True)
        out.append(_Candidate(schema["name"], f"tool {t.name!r}", schema, handler))
    return out


def _utility_candidates(name: str, entries: Iterable[Any], tool_timeout) -> list[_Candidate]:
    """``{schema, handler_key}`` rows (live selection or cache) -> candidates; malformed rows dropped."""
    out: list[_Candidate] = []
    for raw in entries:
        schema, key = (raw.get("schema"), raw.get("handler_key")) if isinstance(raw, dict) else (None, None)
        if isinstance(schema, dict) and key in _UTILITY_HANDLER_FACTORIES and schema.get("name"):
            out.append(_Candidate(schema["name"], f"{_UTILITY_ORIGIN_PREFIX}{key!r}", schema,
                                  _UTILITY_HANDLER_FACTORIES[key](name, tool_timeout)))
    return out


def _resolve_name_collisions(name: str, candidates: list[_Candidate]) -> list[_Candidate]:
    """Preflight name collisions: exact duplicates dropped silently; a utility normalizing onto
    a native tool's name is shadowed (native wins); any other multi-origin collision skips every
    colliding entry (fail closed). Returns survivors in order."""
    unique: list[_Candidate] = []
    origins_by_name: dict[str, set[str]] = {}
    for c in candidates:
        origins = origins_by_name.setdefault(c.registry_name, set())
        if c.origin in origins:
            logger.debug("MCP server '%s': duplicate registration candidate %s for '%s'; keeping one",
                         name, c.origin, c.registry_name)
            continue
        origins.add(c.origin)
        unique.append(c)
    ambiguous: dict[str, list[str]] = {}
    shadowed: set[tuple[str, str]] = set()
    for registry_name, origins in origins_by_name.items():
        if len(origins) <= 1:
            continue
        utility_origins = sorted(o for o in origins if o.startswith(_UTILITY_ORIGIN_PREFIX))
        native_origins = sorted(origins - set(utility_origins))
        if len(native_origins) == 1 and utility_origins:
            shadowed.update((registry_name, o) for o in utility_origins)
            logger.info(
                "MCP server '%s': generated utility %s normalizes onto server-native %s — keeping the native tool "
                "and dropping the utility (the utility only applies when the server has no such tool of its own)",
                name, ", ".join(utility_origins), native_origins[0])
        else:
            ambiguous[registry_name] = sorted(origins)
    for registry_name, origins in sorted(ambiguous.items()):
        logger.error("MCP server '%s': name normalization collision for '%s' from %s; skipping every colliding "
                     "entry instead of choosing an arbitrary handler", name, registry_name, ", ".join(origins))
    return [c for c in unique if c.registry_name not in ambiguous and (c.registry_name, c.origin) not in shadowed]


def _register_candidates(name: str, candidates: list[_Candidate], *, check_fn: Callable,
                         scope: Callable[[], Optional[str]], lazy: bool, key=None, execution_timeout=None) -> list[str]:
    """Register candidates under toolset ``mcp-{name}``; returns the names that landed. The
    ownership pre-check is advisory (servers connect in parallel): ``registry.register()`` is
    the atomic gate and its verdict is re-read after every call. *key* is the connection whose
    ``_server_tool_scopes`` records the registering scope (default: this scope's own)."""
    from tools.registry import registry
    toolset_name = f"mcp-{name}"
    registered: list[str] = []
    scope_value = scope()
    if key is None:
        key = _server_key(name, scope_value, current=False)
    for c in candidates:
        existing_toolset = registry.get_toolset_for_tool(c.registry_name)
        if existing_toolset and existing_toolset != toolset_name:
            if lazy:
                if not c.is_utility:
                    logger.warning("MCP server '%s' (lazy): cached tool '%s' collides with toolset '%s' — skipping",
                                   name, c.registry_name, existing_toolset)
            elif existing_toolset.startswith("mcp-"):
                logger.error("MCP server '%s': %s normalizes to '%s', already owned by MCP toolset '%s' — skipping to "
                             "preserve the existing owner", name, c.origin, c.registry_name, existing_toolset)
            else:
                logger.warning("MCP server '%s': %s (→ '%s') collides with built-in tool in toolset '%s' — skipping to "
                               "preserve built-in", name, c.origin, c.registry_name, existing_toolset)
            continue
        registry.register(
            name=c.registry_name, toolset=toolset_name, schema=c.schema, handler=c.handler, check_fn=check_fn,
            is_async=False, description=c.schema.get("description") or "", scope=scope_value,
            execution_timeout=execution_timeout)
        if registry.get_toolset_for_tool(c.registry_name) == toolset_name:
            _track_mcp_tool_server(c.registry_name, name)
            if scope_value is not None:
                with _store.lock:
                    _store.tool_scopes.setdefault(key, set()).add(scope_value)
            registered.append(c.registry_name)
        elif not lazy:
            logger.error("MCP server '%s': registration of %s as '%s' was rejected by the registry; "
                         "skipping provenance/count updates", name, c.origin, c.registry_name)
    if registered:
        registry.register_toolset_alias(name, toolset_name)
    return registered


def _write_schema_cache(name: str, server: "MCPServerTask", config: dict, should_register) -> None:
    """Write-through: persist the manifest so the next startup registers this server lazily (no spawn). Never raises."""
    try:
        from tools.mcp.schema import config_fingerprint, write_cache_entry
        tools_payload = []
        for t in server._tools:
            if not should_register(t.name):
                continue
            # mcp 2.0 renamed every Tool model field to snake_case and left camelCase as a
            # *serialization* alias only, which pydantic does not apply to attribute access: a bare
            # camelCase getattr returns None on 2.x instead of raising.
            schema_obj = mcp_field(t, "input_schema", "inputSchema")
            tools_payload.append({
                "name": t.name, "description": t.description or "",
                "inputSchema": schema_obj if isinstance(schema_obj, dict) else {},
                "annotations": {"readOnlyHint": _annotation_read_only_hint(t)},
            })
        utility_payload = [{"schema": e["schema"], "handler_key": e["handler_key"]}
                           for e in _select_utility_schemas(name, server, config)]
        cache_meta = getattr(server, "_list_cache_meta", None) or {}
        write_cache_entry(name, config_fingerprint(config), tools=tools_payload, utility_tools=utility_payload,
                          ttl_ms=cache_meta.get("ttl_ms"), cache_scope=cache_meta.get("cache_scope"))
    except Exception as exc:
        logger.debug("MCP schema cache write failed for '%s': %s", name, exc)


def _register_server_tools(name: str, server: "MCPServerTask", config: dict) -> list[str]:
    """Register a connected server's tools plus utilities (initial discovery and list_changed
    refresh); returns the names. Toolset aliases derive from the live registry, not
    ``tools.toolsets.TOOLSETS``; lossy normalization collisions (``read-file``/``read_file``) fail closed."""
    should_register = _make_tool_filter(name, config)
    key = _server_key_for_task(server)
    _record_tool_trust_metadata(name, config, server._tools, key)
    _warn_unknown_cost_keys(name, key, [t.name for t in server._tools if getattr(t, "name", None)])
    candidates = _tool_candidates(name, server._tools, should_register, server.tool_timeout)
    candidates += _utility_candidates(name, _select_utility_schemas(name, server, config), server.tool_timeout)
    if (_models._server_registry_scope(key) or '').startswith('editor-session:'):
        import json
        from persistence.core.errors import AuthorityRefusal
        manifest = json.dumps({c.registry_name: c.schema for c in candidates}, sort_keys=True)
        frozen = getattr(server, '_editor_frozen_manifest', None)
        if frozen is None:
            frozen = manifest
        elif manifest != frozen:
            raise AuthorityRefusal('acp_mcp_schema_changed')
        server._editor_frozen_manifest = frozen
    registered = _register_candidates(
        name, _resolve_name_collisions(name, candidates),
        check_fn=_make_check_fn(name), scope=lambda: _models._server_registry_scope(key), lazy=False, key=key,
        execution_timeout=config.get("timeout"))
    if registered and not (_models._server_registry_scope(key) or '').startswith('editor-session:'):
        _write_schema_cache(name, server, config, should_register)
    return registered


def _connection_identity(config: dict) -> tuple:
    """What makes one live connection reusable for another profile: the route fingerprint PLUS
    everything that authenticates or secures it (``config_fingerprint`` deliberately excludes
    credentials so the schema cache survives a token rotation). Two profiles pointing at the same URL
    with different headers/env/auth/client certificates/TLS policy are two identities; borrowing
    across them would call tools as the other user, or under the other profile's ``ssl_verify`` /
    ``strict_redirect_headers``."""
    from tools.mcp.schema import config_fingerprint

    def _frozen(value):
        return json.dumps(value or {}, sort_keys=True, default=str)

    return (config_fingerprint(config), _frozen(config.get("env")), _frozen(config.get("headers")),
            _auth_type(config), _frozen(config.get("client_cert")), _frozen(config.get("client_key")),
            config.get("ssl_verify", True), bool(config.get("strict_redirect_headers")))


def _auth_type(config: dict) -> str:
    return (config.get("auth") or "").lower().strip()


def _identity_digest(resolved: list) -> str:
    """Only the hash of a connection's resolved inputs is kept: they carry secrets."""
    return hashlib.sha256(json.dumps(resolved, sort_keys=True, default=str).encode()).hexdigest()


def _adopter_identity_digest(server_name: str, config: dict) -> str | None:
    """Digest of what a connection is opened with that the config does not show, resolved in the
    CURRENT profile's scope by the transport's own resolvers: a stdio child's executable (bare
    ``npx``/``node`` may resolve under the profile's home), env (external secret-source values) and
    default cwd; an HTTP connection's URL and headers after a ``server_json`` live endpoint and
    ``identity_header`` (``value_from: profile``). The transport publishes the digest of the very
    inputs each attempt connects with; an adopter recomputes it here. A resolver failure refuses
    adoption for this server only, never discovery for the whole scope. None is the one refuse
    sentinel: no connectable config, no live endpoint, or a resolver failure."""
    from tools.mcp.transport import LiveEndpointUnavailable, _connect_inputs

    if "url" not in config and not config.get("command"):
        return None
    try:
        inputs, _ = _connect_inputs(server_name, config)
    except LiveEndpointUnavailable:
        return None
    except Exception as exc:
        logger.warning("MCP server '%s': cannot resolve this profile's connection identity (%s); "
                       "not adopting another profile's connection", server_name, exc)
        return None
    return _identity_digest(inputs)


def _same_server_route(server: Any, config: dict, *, cross_profile: bool = False,
                       resolved_identity: str | None = None) -> bool:
    """Whether *server* matches *config*. Across profiles the static config is not enough: OAuth
    tokens live in the owner's token store (never reusable), and secret-source env, the profile
    identity header and the default cwd resolve per profile, so the adopter's resolution
    (*resolved_identity*, computed by the caller outside the registry lock; None refuses) must hash
    to what the owner connected with. Within one profile the connection is the profile's: its
    default cwd resolves in the connection task's own context, never per session."""
    if _connection_identity(getattr(server, "_config", {}) or {}) != _connection_identity(config):
        return False
    if not cross_profile:
        return True
    # Identities match, so both sides carry the same normalised auth type.
    recorded = getattr(server, "_resolved_identity", None)
    return (_auth_type(config) != "oauth" and recorded is not None
            and resolved_identity is not None and recorded == resolved_identity)


def _remove_adopter_scope_if_owned_free(
    key: Any,
    name: str,
    scope: str,
    *,
    expected_admitted: Any = None,
    check_admitted: bool = False,
) -> None:
    """Drop *scope*'s adoption of *key* (caller holds ``_SCOPE_REFRESH_LOCKS``) unless *scope* now
    has its own connection for *name* or its recorded admission changed."""
    own = _server_key(name, scope, current=False)
    with _store.lock:
        can_remove = (
            scope in _store.tool_scopes.get(key, ())
            and (not check_admitted or _store.adopted_identities.get(key, {}).get(scope) == expected_admitted)
            and own not in _store.servers
            and own not in _store.lazy_configs
            and own not in _store.connecting
        )
    if can_remove:
        _remove_server_scope(key, scope)


def check_adopter_pre_wake_grant(key: Any, name: str, server: Any, scope: str) -> str:
    """Atomically (under the scope refresh lock) verify an adopting profile's pre-wake grant
    against its current config and recorded admission, detaching only on a confirmed mismatch.
    The scope lock is released before the caller waits on reconnect.

    Returns ``"allow"``, ``"unavailable"``, or ``"revoked"``.
    """
    from tools.mcp.manager import _owner_secret_scope  # health: allow PLC0415 -- avoid handlers<->manager cycle

    with _SCOPE_REFRESH_LOCKS[hash(scope) % len(_SCOPE_REFRESH_LOCKS)]:
        with _store.lock:
            if _store.servers.get(key) is not server or scope not in _store.tool_scopes.get(key, ()):
                return "revoked"
            recorded = _store.adopted_identities.get(key, {}).get(scope)
        with _owner_secret_scope():
            config = _transport._load_mcp_config().get(name)
        if config is None or not mcp_server_enabled(config) or _auth_type(config) == "oauth":
            _remove_adopter_scope_if_owned_free(key, name, scope, expected_admitted=recorded, check_admitted=True)
            return "revoked"
        try:
            _transport._require_rendered_remote(name, config)
        except _transport._UnresolvedMcpEnvError:
            return "unavailable"
        if not _same_server_route(server, config, cross_profile=False) or recorded is None:
            _remove_adopter_scope_if_owned_free(key, name, scope, expected_admitted=recorded, check_admitted=True)
            return "revoked"
        with _owner_secret_scope():
            current_digest = _adopter_identity_digest(name, config)
        if current_digest is None:
            return "unavailable"
        if current_digest != recorded:
            _remove_adopter_scope_if_owned_free(key, name, scope, expected_admitted=recorded, check_admitted=True)
            return "revoked"
        return "allow"


def reconcile_adopter_utilities(servers: dict, scope: str | None) -> None:
    """Utility switches belong to the borrower, not the shared connection's route."""
    if scope is None:
        return
    with _store.lock:
        borrowed = [(key, server) for key, server in _store.servers.items()
                    if _key_scope(key) != scope and scope in _store.tool_scopes.get(key, ())
                    and server.session is not None]
    for key, server in borrowed:
        name = _key_name(key)
        config = servers.get(name)
        if not config or not mcp_server_enabled(config):
            continue
        utilities = {_schema.mcp_prefixed_tool_name(name, key_name)
                     for key_name, family in _UTILITY_CAPABILITY_ATTRS.items() if family in ("resources", "prompts")}
        wanted = {row["schema"]["name"] for row in _select_utility_schemas(name, server, config)}
        current = set(registry.get_tool_names_for_toolset(f"mcp-{name}"))
        changed = (current ^ wanted) & utilities
        if not changed:
            continue
        # Native tools shadow generated wrappers and must survive a utility toggle.
        allowed = _make_tool_filter(name, config)
        changed.difference_update(_schema.mcp_prefixed_tool_name(name, tool.name)
                                  for tool in server._tools if allowed(tool.name))
        if changed:
            restore_adopter_overlay_for_server(key, name, server, scope, replace_view=True)


def restore_adopter_overlay_for_server(
    key: Any, name: str, server: Any, scope: str, *, replace_view: bool = False,
) -> bool:
    """Re-read current adopter config under the scope lock, revalidate against the live session,
    and publish *name*'s overlay atomically on the MCP loop without touching other servers."""
    from tools.mcp.manager import _owner_secret_scope  # health: allow PLC0415 -- avoid handlers<->manager cycle

    with _SCOPE_REFRESH_LOCKS[hash(scope) % len(_SCOPE_REFRESH_LOCKS)]:
        with _store.lock:
            if _store.servers.get(key) is not server or scope not in _store.tool_scopes.get(key, ()):
                return False
        with _owner_secret_scope():
            config = _transport._load_mcp_config().get(name)
        if config is None or not mcp_server_enabled(config):
            _remove_adopter_scope_if_owned_free(key, name, scope)
            return False
        try:
            _transport._require_rendered_remote(name, config)
        except _transport._UnresolvedMcpEnvError:
            return False
        expected_session = getattr(server, "session", None)
        if expected_session is None or not _loop._server_is_ready(server):
            return False
        expected_gen = server._generation
        with _owner_secret_scope():
            resolved_id = _adopter_identity_digest(name, config)
        if resolved_id is None:
            return False
        if not _same_server_route(server, config, cross_profile=True, resolved_identity=resolved_id):
            if (
                getattr(server, "session", None) is expected_session
                and server._generation == expected_gen
            ):
                _remove_adopter_scope_if_owned_free(key, name, scope)
            return False
        candidates = _tool_candidates(name, server._tools, _make_tool_filter(name, config), server.tool_timeout)
        candidates += _utility_candidates(
            name, _select_utility_schemas(name, server, config), server.tool_timeout)
        resolved_candidates = _resolve_name_collisions(name, candidates)
        loop = _store.loop
        if loop is None or not loop.is_running():
            return False
        caller_ctx = contextvars.copy_context()

        async def _publish_if_live() -> bool:
            def _do_publish() -> bool:
                with _store.lock:
                    if _store.servers.get(key) is not server or scope not in _store.tool_scopes.get(key, ()):
                        return False
                    if replace_view and (_resolve_server_key(name, scope, current=False) != key
                                                  or _server_key(name, scope, current=False) in _store.connecting):
                        return False
                if (
                    getattr(server, "session", None) is not expected_session
                    or not _loop._server_is_ready(server)
                    or server._generation != expected_gen
                    or not _same_server_route(server, config, cross_profile=True, resolved_identity=resolved_id)
                ):
                    return False
                _record_scope_trust(name, config, scope)
                names = _register_candidates(
                    name, resolved_candidates,
                    check_fn=_make_check_fn(name), scope=lambda: scope, lazy=False, key=key,
                    execution_timeout=config.get("timeout"))
                if replace_view:
                    previous = server._adopter_tool_names.get(scope, set())
                    for stale in previous - set(names):
                        if registry.get_toolset_for_tool(stale) == f"mcp-{name}":
                            registry.deregister(stale, scope=scope)
                    _restore_server_toolset_alias(key)
                with _store.lock:
                    _store.adopted_identities.setdefault(key, {})[scope] = resolved_id
                    adopter_tools = getattr(server, "_adopter_tool_names", None)
                    if (names or replace_view) and isinstance(adopter_tools, dict):
                        adopter_tools[scope] = set(names)
                    if names:
                        server._registered_tool_names = sorted(
                            set(getattr(server, "_registered_tool_names", []) or ()) | set(names))
                return bool(names)

            return caller_ctx.run(_do_publish)

        return bool(_loop._run_on_mcp_loop(_publish_if_live, timeout=5.0))


def register_connected_into_current_scope(servers: dict) -> int:
    """Serialize shared-scope reconciliation and registration for one discovery pass."""
    scope = _models._mcp_registry_scope()
    if scope is None:
        return 0
    with _SCOPE_REFRESH_LOCKS[hash(scope) % len(_SCOPE_REFRESH_LOCKS)]:
        return _register_connected_into_current_scope(servers)


def _register_connected_into_current_scope(servers: dict) -> int:
    """Heal the current profile's MCP overlay from already-connected shared servers.

    A shared live connection remains owned by the profile that opened it, but a profile with the
    same route must still receive its callable tool entries. The current profile's config is the
    allowlist, and route fingerprints prevent borrowing a differently-authenticated connection.
    Missing or changed config entries remove only this profile's overlay.
    """
    from tools.registry import registry

    scope = _models._mcp_registry_scope()
    if scope is None:
        return 0

    # A session tool scope owns the editor's servers. The profile's config is not their allowlist
    # (the session's frozen manifest is), so a pass that connects a profile server leaves them alone.
    session_owned = _models._is_session_tool_scope(scope)
    with _store.lock:
        omitted = {_key_name(key) for key, scopes in _store.tool_scopes.items()
                   if scope in scopes and _key_name(key) not in servers
                   and not (session_owned and _key_scope(key) == scope)}
        foreign = {_key_name(key) for key in _store.servers if _key_scope(key) != scope}
    from tools.mcp.manager import _owner_secret_scope  # health: allow PLC0415 -- avoid handlers<->manager cycle
    with _owner_secret_scope():
        profile_servers = _transport._load_mcp_config() if omitted else {}
        judged = {**{name: profile_servers.get(name) for name in omitted}, **servers}
        resolved_ids = {name: _adopter_identity_digest(name, config)
                        for name, config in judged.items()
                        if name in foreign and config is not None and mcp_server_enabled(config)}

    with _store.lock:
        stale = []
        for key, scopes in _store.tool_scopes.items():
            if scope not in scopes:
                continue
            name = _key_name(key)
            if name not in judged:
                continue
            server = _store.servers.get(key)
            config = judged[name]
            cross_profile = _key_scope(key) != scope
            if (config is None or not mcp_server_enabled(config) or server is None
                    or getattr(server, "session", None) is None
                    or not _same_server_route(server, config, cross_profile=cross_profile,
                                              resolved_identity=resolved_ids.get(name))):
                stale.append(key)
            elif cross_profile:
                _store.adopted_identities.setdefault(key, {})[scope] = resolved_ids.get(name)
    for key in stale:
        _remove_server_scope(key, scope)

    registered_servers = 0
    for name, config in servers.items():
        if not mcp_server_enabled(config):
            continue
        with _store.lock:
            if _server_key(name, scope, current=False) in _store.servers:
                continue
            if session_owned and _resolve_server_key(name, scope, current=False) in _store.servers:
                # The serving profile's own connection: a session tool scope reaches it directly
                # (``_resolve_server_key``), so there is nothing to adopt and nothing to leave behind.
                continue
            shared = [(key, live) for key, live in _store.servers.items()
                      if _key_name(key) == name and getattr(live, "session", None) is not None
                      and _same_server_route(live, config, cross_profile=True,
                                             resolved_identity=resolved_ids.get(name))]
        if not shared:
            continue
        key, server = shared[0]
        with _store.lock:
            _store.tool_scopes.setdefault(key, set()).add(scope)
            _store.adopted_identities.setdefault(key, {})[scope] = resolved_ids.get(name)
        _record_scope_trust(name, config, scope)
        if registry.get_tool_names_for_toolset(f"mcp-{name}"):
            continue
        candidates = _tool_candidates(name, server._tools, _make_tool_filter(name, config), server.tool_timeout)
        candidates += _utility_candidates(
            name, _select_utility_schemas(name, server, config), server.tool_timeout)
        names = _register_candidates(
            name, _resolve_name_collisions(name, candidates),
            check_fn=_make_check_fn(name), scope=lambda: scope, lazy=False, key=key,
            execution_timeout=config.get("timeout"))
        if names:
            registered_servers += 1
            with _store.lock:
                adopter_tools = getattr(server, "_adopter_tool_names", None)
                if isinstance(adopter_tools, dict):
                    adopter_tools[scope] = set(names)
                server._registered_tool_names = sorted(
                    set(getattr(server, "_registered_tool_names", []) or ()) | set(names))
    return registered_servers


def _register_from_cache_sync(name: str, config: dict, entry: dict) -> list[str]:
    """Lazy startup: register from a cached manifest with no child process (first real call goes
    through ``_ensure_lazy_server_connected``). Trust metadata is recorded first so the
    call-time gate is identical for live and cached registrations.

    Lazy startup (#56832, design by Vansh5632): tools appear in the registry immediately; the first real
    call routes through ``_get_connected_server_for_call`` → ``_ensure_lazy_server_connected``.
    """
    from tools.mcp.schema import config_fingerprint, tools_from_cache_entry, utility_tools_from_cache_entry
    tool_timeout = _resolve_tool_timeout(config)
    cached_tools = _cached_tools(tools_from_cache_entry(entry))
    _record_tool_trust_metadata(name, config, cached_tools)
    candidates = _tool_candidates(name, cached_tools, _make_tool_filter(name, config), tool_timeout)
    candidates += _utility_candidates(name, utility_tools_from_cache_entry(entry), tool_timeout)
    registered = _register_candidates(
        name, candidates, check_fn=_make_check_fn(name), scope=_models._mcp_registry_scope, lazy=True,
        execution_timeout=config.get("timeout"))
    if registered:
        with _store.lock:
            key = _server_key(name)
            _store.lazy_configs[key] = dict(config)
            _store.lazy_fingerprints[key] = config_fingerprint(config)
            _store.lazy_tool_names[key] = list(registered)
        logger.info("MCP server '%s' (lazy): registered %d tool(s) from schema cache", name, len(registered))
    return registered
