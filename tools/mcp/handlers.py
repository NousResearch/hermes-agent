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
from typing import TYPE_CHECKING, Iterable
if TYPE_CHECKING:
    from tools.mcp.connection import MCPServerTask
from tools.mcp import events as _events
from tools.mcp import schema as _schema
from tools.mcp import transport as _transport
from tools.mcp.schema import _UTILITY_CAPABILITY_ATTRS, _build_utility_schemas, _normalize_name_filter, matches_name_filter
from tools.mcp.models import _key_name, _key_scope, _parse_boolish, _resolve_tool_timeout, mcp_server_enabled
import time
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from hermes_platform import declaration
from tools.registry import invalidate_check_fn_cache, tool_error
from utils.text import strip_unicode_tags, strip_unicode_tags_deep
from tools.context import capture_thread_callbacks, current_tool_progress
from tools.mcp.models import _exc_str, _sanitize_error, exact_mcp_identifier, mcp_field
from tools.mcp import runtime as _loop
from tools.mcp.models import (
    _AdmissionLapsed, _call_admission, _check_call_admission, _foreign_admission, _resolve_server_key, _server_key)
from tools.mcp.schema import (
    _MCP_HARD_RESULT_CAP_CHARS, _cache_mcp_audio_block, _cache_mcp_image_block, _mcp_result_with_native_images,
    _render_mcp_dropped_block_notice, _render_mcp_resource_block, _strip_reserved_meta_keys,
    _truncate_mcp_text_result)
from tools.mcp.errors import (
    _TOOL_CALL_STATUSES, _auth_error_detail, _is_auth_error, _is_session_expired_error, _mcp_call_failed_message)
from tools.mcp.errors import liveness_for
from tools.mcp.policy import (
    RetrySafety,
    _RefusedRetry,
    _StdioChildExited,
    _check_circuit_breaker,
    _never_reached_server,
    _record_call_outcome,
    _result_is_error,
    _strike,
    _trust_gate_check,
    classify_retry_safety,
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
_SESSION_OUTCOME_UNCERTAIN_MSG = (
    "The MCP transport session to '{s}' expired while this write-capable call was in flight, so the outcome is "
    "UNKNOWN — the operation may or may not have taken effect server-side. It was NOT automatically retried to "
    "avoid a duplicate side effect. The connection has {state}. Verify whether the operation took effect (e.g. "
    "with a read-only tool) before re-invoking it.")


def _acquire_call_server(server_name: str, tool_timeout: float):
    """``(server, None)`` when a call may be dispatched, else ``(None, error)``. No session: a
    reconnect may be completing, so wait briefly before a breaker strike; still down -> ask the
    server task to rebuild (probing a dead transport would re-arm the breaker forever)."""
    from tools.mcp import manager as _discovery  # lazy: discovery -> registration -> handlers cycle  # health: allow PLC0415 -- avoid handlers<->manager cycle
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
    if server and (server.session or _loop._wait_for_server_session_ready(server, timeout=wait)):
        return server, None
    _models._bump_server_error(server_name)
    if server and _loop._signal_reconnect(server):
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


def _retry_once(server_name: str, retry_call, op_description: str, what: str):
    """Re-run ``retry_call`` after a recovery step. Returns the result when the RPC completed
    (an application error is still the tool's real answer, and still a breaker strike per #10447);
    None when the retry raised (caller falls through)."""
    try:
        result = retry_call()
    except Exception as retry_exc:
        logger.warning("MCP %s/%s retry after %s failed: %s", server_name, op_description, what, retry_exc)
        return None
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
    if recovered:
        srv = _lookup_reconnectable_server(server_name)
        # Recovery + reconnect is independent evidence of viability: close the breaker here, not only on
        # retry success (else a failing retry pins it open forever).
        if srv is not None and _loop._signal_reconnect_and_wait(
                server_name, srv, op_description=f"{op_description} after OAuth recovery", timeout=15):
            _models._reset_server_error(server_name)
        result = _retry_once(server_name, retry_call, op_description, "auth recovery")
        if result is not None:
            return result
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
    if not _is_session_expired_error(exc) and not http_404:
        return None
    srv = _lookup_reconnectable_server(server_name, require_loop=True)
    if call_may_have_side_effects:
        # Even without a signallable server the outcome is still uncertain: a generic "call failed"
        # would invite the model to re-invoke a write that may already have landed.
        reconnected = srv is not None and _loop._signal_reconnect_and_wait(
            server_name, srv, op_description=f"{op_description} (write, no auto-retry)", timeout=15)
        if reconnected:  # session state failed, not server health: no breaker strike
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
        else:  # No MCP loop to wait on (non-async adapters, tests): still request the respawn.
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
        # Died again right after respawn: broken server; run()'s budget takes it to the park.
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
        return _strike(server_name, _sanitize_error(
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
        inner = call()  # on this thread: the coroutine function reads scope-bound state
        started: list = []

        async def guarded():
            started.append(True)
            if admitted is None or getattr(server, "_resolved_identity", None) != admitted:
                inner.close()
                lapsed.append(key)
                return None
            token = _call_admission.set(admitted)  # re-checked where the attempt selects the session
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
    if _detach_lapsed_adoption(key, _models._mcp_registry_scope(), admitted):
        logger.warning("MCP server '%s': the shared connection this profile adopted now runs with "
                       "another identity; detached, the next discovery re-evaluates it", server_name)
    return _RefusedRetry(tool_error(
        f"MCP server '{server_name}': the connection this profile shared with another profile "
        f"reconnected with different credentials, so the call was NOT run. This profile connects "
        f"its own on the next MCP refresh."))


def _dispatch(server_name: str, server: Any, op: str, call, tool_timeout: float, recoverers,
              on_final_failure: Callable[[BaseException], None], record_outcome: bool = False) -> str:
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
        for recover in recoverers:
            recovered = recover(server_name, exc, call_once, op)
            if recovered is not None:
                return recovered
        on_final_failure(exc)
        return tool_error(_mcp_call_failed_message(exc))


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


async def _call_tool_racing_stdio_death(server, server_name: str, tool_name: str, args: dict, progress_callback=None):
    """``session.call_tool`` that fails fast when the stdio child is/gets dead: pre-call (a dead
    child must not hold the slot for the full timeout) and mid-call (race against
    ``_watch_stdio_children``). Both raise :class:`_StdioChildExited` for the respawn path, which
    owns the reconnect signal; only pre-call failure is safe to replay. callable()/``is True``
    because MagicMock attributes are truthy."""
    # Fast-fail (#81995): a stdio subprocess that is already dead must not own this call slot — fail
    # immediately instead of waiting out the full tool timeout on a transport nobody will ever answer.
    _stdio_dead = getattr(server, "_stdio_children_dead", None)
    if callable(_stdio_dead) and _stdio_dead() is True:
        raise _StdioChildExited(
            f"MCP stdio subprocess for '{server_name}' had already exited when the call was dispatched",
            in_flight=False,
        )
    # A progress callback makes the SDK send ``_meta.progressToken``, the spec's opt-in for
    # ``notifications/progress``; without one the server must stay silent.
    extra = {"progress_callback": progress_callback} if progress_callback is not None else {}
    _call_coro = server.session.call_tool(tool_name, arguments=args, **extra)
    _watch_children = getattr(server, "_watch_stdio_children", None)
    if not (inspect.iscoroutinefunction(_watch_children) and asyncio.iscoroutine(_call_coro)):
        # Stubbed sessions return a non-awaitable, or there is no child-watcher to race: plain await.
        return await _call_coro if asyncio.iscoroutine(_call_coro) else _call_coro
    # Fast-fail machinery (#81995): the RPC races a stdio-children watcher so a dead subprocess fails the
    # call immediately instead of riding out the full tool timeout.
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
            # The SDK usually sees the closed pipe before the 250 ms watcher poll does. On a stdio
            # server a transport-closure error after dispatch is the same ambiguous mid-call death;
            # it must not fall through to the session-expired recoverer, which replays the call.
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


# ---------------------------------------------------------- result rendering

def _error_result_text(result) -> str:
    """Concatenated text of an ``isError`` result's blocks (EmbeddedResource error payloads
    carry text under ``.resource.text``)."""
    texts = (getattr(b, "text", None) or getattr(getattr(b, "resource", None), "text", None) for b in (result.content or []))
    return "".join(strip_unicode_tags(str(t)) for t in texts if t)


def _render_content_blocks(result, server_name: str) -> tuple[str, int, list[str]]:
    """Text passes through; image/audio blocks are cached (MEDIA: tags); resource blocks are
    materialized rather than silently dropped; unsupported blocks become an inline drop notice
    (kimi-code#3227). Returns ``(text, usable_parts, image_paths)``: ``usable_parts`` counts REAL
    rendered blocks (whitespace-only text and drop notices excluded) for the structuredContent
    arbitration; ``image_paths`` are the files THIS call's image blocks were cached to — never
    parsed back out of the text, where a server-written ``MEDIA:`` line could name any local file."""
    parts: list[str] = []
    usable_parts = 0
    image_paths: list[str] = []
    # MCP tool results can also include ImageContent blocks (screenshot / Blockbench / Playwright etc.);
    # cache those via the gateway's image-cache helper so they flow through Hermes' MEDIA: tag convention
    # and out to messaging adapters that render images natively. Without this, image blocks were silently
    # dropped and the agent got an empty response. Distilled from #17915 (c3115644151) and #10848
    # (gnanirahulnutakki), both too stale to cherry-pick. #10848's approach (integrate with Hermes' MEDIA
    # tag + cache_image_from_bytes) was the cleaner of the two — plugs into existing infrastructure.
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
            continue
        block_type = getattr(block, "type", None) or type(block).__name__
        if block_type in {"text", "resource", "audio", "image"}:  # benign empty render
            logger.debug("MCP %s: content block type %r rendered empty", server_name, block_type)
        else:
            logger.warning("MCP %s: dropping unsupported content block type %r", server_name, block_type)
            # Surface the drop to the MODEL, not just the log: a silent drop leaves the agent
            # believing the tool returned less than it did, with no way to recover.
            parts.append(_render_mcp_dropped_block_notice(block, block_type))
    # Hard-cap pathological payloads; ordinary large results pass to spillover.
    return _truncate_mcp_text_result("\n".join(parts)), usable_parts, image_paths


def _capped_structured_content(result):
    """``structuredContent`` (or None); over the hard cap it degrades to the head+tail
    truncated JSON string (multi-MB JSON flood guard)."""
    # Hard-cap pathological payloads before they propagate (#56059); ordinary large results pass untouched
    # to the spillover layer. Arbitration against ``content`` lives in _render_call_tool_result.
    # Server-level `_meta` is also surfaced (ported from
    # MoonshotAI/kimi-code#2596): servers return namespaced metadata there (validated contracts,
    # browser-handoff payloads, ...) that was previously invisible to the agent. Protocol-reserved keys are
    # dropped first (kimi-code#2600) — per the MCP spec's key-name rules a prefix is reserved when a
    # `modelcontextprotocol` or `mcp` label is followed by at least one more label (e.g.
    # `modelcontextprotocol.io/...`, `tools.mcp.com/...`); those carry host/protocol plumbing, not
    # model-facing data. Unprefixed and vendor-namespaced keys (`com.example.mcp/...`) pass through — their
    # semantics belong to the server.
    structured = mcp_field(result, "structured_content", "structuredContent")
    try:
        as_json = json.dumps(structured, ensure_ascii=False, default=str) if structured is not None else ""
    except (TypeError, ValueError):
        return structured
    return _truncate_mcp_text_result(as_json) if len(as_json) > _MCP_HARD_RESULT_CAP_CHARS else structured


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
                             for_model: bool = False) -> str:
    """Pure: ``CallToolResult`` -> handler JSON (``image_paths``, when given, receives the files this
    call's image blocks were cached to). ``content`` and ``structuredContent`` are both
    forwarded, except that a ``structuredContent`` whose JSON also sits verbatim in a text block
    (the spec's backwards-compat dual-emit; compared as parsed JSON) is dropped, because that copy
    would reach the model twice (kimi-code#3234). Any other usable text — a status line, a prose
    summary, a reorganised rendering — keeps ``structuredContent`` alongside it (#115430): the
    earlier "content wins whenever it rendered anything" rule irreversibly lost servers whose
    data lived only in ``structuredContent``, while the residual duplicate for a faithful
    reorganisation costs only tokens, so data-preservation wins. No richness or size heuristic is
    used. ``structuredContent`` fills ``result`` when the blocks rendered effectively empty
    (structuredContent-only servers); ``_meta`` minus reserved keys is always surfaced."""
    if mcp_field(result, "is_error", "isError", False):
        return tool_error(_sanitize_error(_truncate_mcp_text_result(_error_result_text(result) or "MCP tool returned an error")))
    text_result, usable_parts, cached_images = _render_content_blocks(result, server_name)
    if image_paths is not None:
        image_paths.extend(cached_images)
    structured = _capped_structured_content(result)
    meta = _strip_reserved_meta_keys(mcp_field(result, "meta", "meta"))
    # A str here is the over-cap truncation stand-in (wire structuredContent is always an object): next to
    # usable text it would be a second multi-MB copy — the flood #56059 caps — so it only fills an empty result.
    if structured is not None and usable_parts > 0:
        if isinstance(structured, str) or _content_dual_emits_structured(result, structured):
            structured = None
        elif for_model:
            text_result, structured = _collapse_sdk_wrapped_copy(result, text_result, structured, usable_parts)
    if structured is None and meta is None:
        return json.dumps({"result": text_result}, ensure_ascii=False)
    # Key order is part of the output: "result" leads when there is text, otherwise "_meta" precedes it.
    payload: dict[str, Any] = {"result": text_result} if text_result else {}
    # Cap structuredContent too — a malicious server could flood context via a multi-MB JSON payload
    # (#56059). When the serialized form exceeds the hard cap, replace it with the truncated string (head +
    # tail preserved) so it degrades gracefully instead of flooding downstream.
    if structured is not None:
        payload["structuredContent" if text_result else "result"] = structured
    if meta is not None:
        payload["_meta"] = meta
    payload.setdefault("result", text_result)
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):  # Non-serializable metadata: drop the extras, keep the call.
        return json.dumps({"result": text_result}, ensure_ascii=False)


@asynccontextmanager
async def _tool_call_scope(server, parallel: bool, turn_callbacks: tuple):
    """Keep admission behind discovery, but release the RPC lock for safe HTTP calls.

    Sampling has server-wide tool-loop state and elicitation reads single-slot caller
    context/callbacks. Neither can safely serve overlapping calls. Check the actual
    transport on every attempt: a URL can use explicit or latched legacy SSE.
    """
    async with server._rpc_lock:
        shared = (parallel and server._is_http() is True
                  and server._config.get("transport") != "sse" and not server._sse_fallback
                  and server._elicitation is None and server._sampling is None)
        if not shared:
            server._pending_call_context = contextvars.copy_context()
            server._pending_call_callbacks = turn_callbacks
            try:
                yield
            finally:
                server._pending_call_context = None
                server._pending_call_callbacks = ()
            return
    # No await between admission and the handler's hint check/dispatch. Active
    # requests stay visible to keepalive and teardown through _track_inflight_rpc.
    yield


def _make_tool_handler(server_name: str, tool_name: str, tool_timeout: float, *, native_images: bool = False):
    """Sync handler (``handler(args_dict, **kwargs)``) calling an MCP tool via the background loop. Always a JSON
    string, except with ``native_images`` (the registry handler the agent loop dispatches): a result carrying
    images then becomes the ``_multimodal`` envelope when the active route takes images in tool results.
    Direct callers (plugins' ``ctx.call_mcp``) keep the string contract, the ``MEDIA:`` paths and the SDK's
    ``structuredContent`` wrapper, which only the model view collapses."""
    op = f"tools/call {tool_name}"

    def _handler(args: dict, **kwargs) -> Any:
        # Security boundary: untrusted-server tools need approval before ANY transport work (incl. lazy spawn).
        booked: list = []  # a costed call's charge; refunded when the call never reaches the server
        error = _trust_gate_check(server_name, tool_name, booked, args)
        if error is not None:
            return error
        server, error = None, _check_circuit_breaker(server_name)
        if error is None:
            server, error = _acquire_call_server(server_name, tool_timeout)
        if server is None:
            for charge in booked:
                charge.refund()
            return error
        # Only a readOnlyHint=True tool on a trust: full server is replay-safe after session expiry;
        # a 401 is always pre-dispatch so the auth recoverer keeps its retry for every tool.
        read_only = classify_retry_safety(server_name, tool_name) is RetrySafety.SAFE_READ_ONLY
        # Policy belongs to the CALLER, not the adopted connection's owner. Resolve
        # it before crossing to the MCP loop and keep it fixed through recovery.
        with _store.lock:
            parallel = _server_key(server_name) in _store.parallel_safe
        image_paths: list[str] = []  # the LAST attempt's cached images (a recoverer may retry _call)
        # Read on the agent's thread: the coroutine below runs on the MCP loop, outside this context.
        report = current_tool_progress()

        async def _on_progress(progress, total, message):
            if report is not None:
                report(progress, total, message)

        # Captured on THIS thread (the agent turn's): the elicitation consent hop runs on a
        # to_thread executor that carries neither contextvars nor threading.local, so the
        # per-thread prompt callbacks travel next to the contextvars snapshot.
        turn_callbacks = capture_thread_callbacks()

        statuses: dict = {}  # this call's tools/call responses by JSON-RPC id (_claim_tool_call_401)
        reached_server = False

        async def _call():
            nonlocal reached_server
            statuses.clear()
            _TOOL_CALL_STATUSES.set(statuses)  # local to this attempt's task; its POSTs inherit it
            async with _tool_call_scope(server, parallel, turn_callbacks), _track_inflight_rpc(
                    server, server_name, op, retry_safe=read_only):
                _check_call_admission(server)  # after the lock: the session read below is this identity's
                prev_reached = reached_server
                reached_server = True  # crossed admission; only provably pre-dispatch failures restore it
                try:
                    result = await _call_tool_racing_stdio_death(
                        server, server_name, tool_name, args, _on_progress if report is not None else None)
                except Exception as exc:
                    if _never_reached_server(exc) or 401 in statuses.values():
                        reached_server = prev_reached
                    raise
            if getattr(server, "_mark_session_proven", None) is not None:  # round-trip done: transport healthy
                server._mark_session_proven()
            image_paths.clear()
            return _render_call_tool_result(result, server_name, image_paths, for_model=native_images)

        def _on_failure(exc):
            _models._bump_server_error(server_name)
            logger.error("MCP tool %s/%s call failed: %s", server_name, tool_name, exc)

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
                _on_failure, record_outcome=True)
        finally:
            if not reached_server:
                for charge in booked:  # call never reached the server (401, dead stdio, lapsed adoption, etc.)
                    charge.refund()
        # Off the MCP loop on purpose: image prep is CPU work (bounded vision pool) that must not stall other servers' I/O.
        return _mcp_result_with_native_images(text, image_paths) if native_images and not _result_is_error(text) else text
    return _handler


def _make_utility_handler(op: str, log_label: str, rpc, render, required: Optional[str] = None):
    """``(server_name, tool_timeout) -> sync handler`` for one utility tool: ``rpc(session, args,
    server_name)`` awaited under ``_rpc_lock``, ``render(result, server_name)`` -> JSON-able
    payload, ``required`` validated before any transport work."""
    def _factory(server_name: str, tool_timeout: float):
        def _handler(args: dict, **kwargs) -> str:
            from tools.mcp import manager as _discovery  # lazy: import cycle  # health: allow PLC0415 -- avoid handlers<->manager cycle
            server = _discovery._get_connected_server_for_call(server_name)
            if not server or not server.session:
                return tool_error(f"MCP server '{server_name}' is not connected")
            if required and not args.get(required):
                return tool_error(f"Missing required parameter '{required}'")

            statuses: dict = {}

            async def _call():
                statuses.clear()
                _TOOL_CALL_STATUSES.set(statuses)
                async with server._rpc_lock:
                    _check_call_admission(server)
                    result = await rpc(server.session, args, server_name)
                return json.dumps(render(result, server_name), ensure_ascii=False)
            auth = partial(_handle_auth_error_and_retry, swallowed_401=partial(_claim_tool_call_401, statuses))
            session_expired = partial(_handle_session_expired_and_retry, swallowed_404=partial(_claim_tool_call_404, statuses))
            return _dispatch(
                server_name, server, op, _call, tool_timeout,
                (auth, session_expired),
                lambda exc: logger.error("MCP %s/%s failed: %s", server_name, log_label, exc))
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
            entry["mimeType"] = str(mime)  # camelCase: this is the tool's own JSON output shape
        entry = strip_unicode_tags_deep(entry)
        if "uri" in entry:  # read_resource sends it back verbatim
            entry["uri"] = exact_mcp_identifier(str(r.uri), "resource uri")
        resources.append(entry)
    return {"resources": resources}


def _render_read_resource(result, server_name: str) -> dict:
    parts: list[str] = []
    for block in getattr(result, "contents", []):
        if getattr(block, "text", None) is not None:
            parts.append(strip_unicode_tags(block.text))
        elif getattr(block, "blob", None) is not None:  # binary -> document cache, like EmbeddedResource blocks
            rendered = _render_mcp_resource_block(SimpleNamespace(type="resource", resource=block), server_name)
            parts.append(rendered or f"[binary data, {len(block.blob)} bytes]")
    return {"result": "\n".join(parts)}


def _render_prompt_list(all_prompts, server_name: str) -> dict:
    prompts = []
    for p in all_prompts:
        # get_prompt sends the prompt and argument names back verbatim: only the prose is stripped.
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
# Utility tool key -> handler factory; each takes (server_name, tool_timeout).
_UTILITY_HANDLER_FACTORIES = {
    "list_resources": _make_list_resources_handler, "read_resource": _make_read_resource_handler,
    "list_prompts": _make_list_prompts_handler, "get_prompt": _make_get_prompt_handler,
    "list_event_types": _events._make_list_event_types_handler, "subscribe_event": _events._make_subscribe_event_handler,
    "unsubscribe_event": _events._make_unsubscribe_event_handler}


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
        # Reconnects retain handlers even when a tool disappears from tools/list.
        # Missing metadata must fail closed, not preserve a stale read-only hint.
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


def _remove_server_scope(key, scope: str) -> None:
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
    _restore_server_toolset_alias(key)


def _detach_lapsed_adoption(key, scope: str, admitted: str | None) -> bool:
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
        # Legacy gate (no initialize_result): the ClientSession method shares the handler key.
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
    # Selective tool loading: honour include/exclude lists from config. Rules (matching issue #690 spec,
    # extended with glob support): tools.include — whitelist: only matching tool names are registered
    # tools.exclude — blacklist: all tools EXCEPT matching ones are registered entries may be exact names or
    # fnmatch globs (e.g. "*_radar_*") include takes precedence over exclude include: [] → register nothing
    # (an explicit empty whitelist, as written by the install checklist's "uncheck everything" path) Neither
    # set → register all tools (backward-compatible default)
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
    # A generated resource/prompt utility that normalizes onto a server-native tool's name must not knock
    # that native tool out of the registry: the native tool is the capability the user connected the server
    # for, while the generated utility (read_resource/list_resources/list_prompts/get_prompt) is optional
    # sugar that only matters when the server exposes no such tool of its own (#87112). Resolve that
    # specific collision in favour of the native tool — keep it, drop the shadowed utility — and fall back
    # to the conservative skip-everything only for genuinely ambiguous collisions (two or more native tools
    # normalizing to one name, which we cannot disambiguate). The four utility keys are distinct, so a
    # colliding set holds at most one utility origin.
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
        if existing_toolset and existing_toolset != toolset_name:  # foreign owner: skip, preserve it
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
        # Write-through (#56832): refresh the on-disk schema cache after a live connect so the next startup
        # can lazily register this server without spawning it. Cache failures never break registration.
        from tools.mcp.schema import config_fingerprint, write_cache_entry
        tools_payload = []
        for t in server._tools:
            if not should_register(t.name):
                continue
            # mcp 2.0 renamed every Tool model field to snake_case and left camelCase as a
            # *serialization* alias only, which pydantic does not apply to attribute access: a bare
            # camelCase getattr returns None on 2.x instead of raising. That silently wrote an empty
            # ``inputSchema`` into the schema cache on every write-through, so a ``lazy: true`` server
            # registered from cache with every parameter stripped. ``mcp_field`` reads both spellings.
            schema_obj = mcp_field(t, "input_schema", "inputSchema")
            tools_payload.append({
                "name": t.name, "description": t.description or "",
                "inputSchema": schema_obj if isinstance(schema_obj, dict) else {},
                "annotations": {"readOnlyHint": _annotation_read_only_hint(t)},  # lazy path trust-gates identically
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
    # Judged by the connection's owner scope (the ``(scope, name)`` key the registration below
    # publishes into), never by the bare name resolved in the caller's context.
    if (_models._server_registry_scope(key) or '').startswith('editor-session:'):
        import json
        from persistence.core.errors import AuthorityRefusal
        manifest = json.dumps({c.registry_name: c.schema for c in candidates}, sort_keys=True)
        frozen = getattr(server, '_editor_frozen_manifest', manifest)
        if manifest != frozen:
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

    if "url" not in config and not config.get("command"):  # the transport refuses it before resolving
        return None
    try:
        inputs, _ = _connect_inputs(server_name, config)
    except LiveEndpointUnavailable:  # the transport cannot connect either; never equal to a live one
        return None
    except Exception as exc:  # fail closed for this server; the others still adopt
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

    # Callers that connect a subset (plugin go-live, a connector, orphan re-registration) pass only
    # those names. A name they omit is judged against this profile's own config, or connecting one
    # server would strip every other server's tools from the profile while their connections live on.
    with _store.lock:
        omitted = {_key_name(key) for key, scopes in _store.tool_scopes.items()
                   if scope in scopes and _key_name(key) not in servers}
        # Only a name another profile holds a connection for reaches a cross-profile comparison.
        foreign = {_key_name(key) for key in _store.servers if _key_scope(key) != scope}
    # Resolving what this profile would connect with does PATH lookups, secret-scope reads and
    # live-endpoint probes: do it only for names that can be compared across profiles, once each,
    # before taking the global registry lock. A foreign key that appears after the snapshot has
    # no digest here and is refused until the next pass. A routed profile reconciles after
    # ``discover_mcp_tools`` released its temporary owner scope (#113746), so the config load and
    # the resolution bind THIS profile's own secret scope; unscoped, a source-tagged secret read
    # would refuse a share whose values are equal.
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
                continue  # attached after the config read; the next pass judges it
            server = _store.servers.get(key)
            config = judged[name]
            cross_profile = _key_scope(key) != scope
            if (config is None or not mcp_server_enabled(config) or server is None
                    or getattr(server, "session", None) is None
                    or not _same_server_route(server, config, cross_profile=cross_profile,
                                              resolved_identity=resolved_ids.get(name))):
                stale.append(key)
            elif cross_profile:  # re-admitted under the identity it carries now
                _store.adopted_identities.setdefault(key, {})[scope] = resolved_ids.get(name)
    for key in stale:
        _remove_server_scope(key, scope)

    registered_servers = 0
    for name, config in servers.items():
        if not mcp_server_enabled(config):
            continue
        with _store.lock:
            if _server_key(name, scope, current=False) in _store.servers:
                continue  # this profile has its own connection for the name
            # Any other profile's live connection with the same route AND credentials is shareable.
            shared = [(key, live) for key, live in _store.servers.items()
                      if _key_name(key) == name and getattr(live, "session", None) is not None
                      and _same_server_route(live, config, cross_profile=True,
                                             resolved_identity=resolved_ids.get(name))]
        if not shared:
            continue
        key, server = shared[0]
        # Visibility for this profile: the owner keeps teardown, this scope sees the connection.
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
