"""Registry-facing sync handlers for MCP tools and utility tools (resources/prompts), plus the per-call recovery
ladder: trust gating, circuit breaker, auth (401) refresh, session-expired reconnect and dead-stdio respawn retry."""

import logging
import asyncio
import contextvars
import inspect
import json
import time
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from hermes_platform import declaration
from tools.registry import invalidate_check_fn_cache, tool_error
from tools.ansi_strip import strip_unicode_tags, strip_unicode_tags_deep
from tools.context import capture_thread_callbacks, current_tool_progress
from tools.mcp.common import _exc_str, _sanitize_error, exact_mcp_identifier, mcp_field, _core
from tools.mcp import loop as _loop
from tools.mcp.content import (
    _MCP_HARD_RESULT_CAP_CHARS, _cache_mcp_audio_block, _cache_mcp_image_block, _mcp_result_with_native_images,
    _render_mcp_dropped_block_notice, _render_mcp_resource_block, _strip_reserved_meta_keys,
    _truncate_mcp_text_result)
from tools.mcp.errors import (
    _auth_error_detail, _is_auth_error, _is_session_expired_error, _mcp_call_failed_message)

logger = logging.getLogger("tools.mcp.client")
_MISSING = object()

declaration.on_change = invalidate_check_fn_cache

_NEEDS_REAUTH_MSG = (
    "MCP server '{s}' requires re-authentication.{detail} Run `hermes mcp login {s}` (or delete the tokens file under "
    "~/.hermes/mcp-tokens/ and restart). Do NOT retry this tool — ask the user to re-authenticate.")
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


def _tool_is_read_only(server_name: str, tool_name: str) -> bool:
    """True only when discovery captured ``readOnlyHint=True`` for the tool. Missing or malformed
    metadata fails safe to False (treated as write-capable). readOnlyHint is a property of the
    connection's tools, so it lives under the connection key."""
    from tools.mcp.scope import _resolve_server_key
    return _core._tool_read_only_hints.get(_resolve_server_key(server_name), {}).get(tool_name) is True


def _trust_approval_key(server_name: str, tool_name: str) -> str:
    """Approval key a session/always answer to the trust gate is kept under: one (server, tool) pair,
    so allowing one write tool never covers the server's others. Session entries are per chat;
    always entries land in the active profile's ``command_allowlist``."""
    return f"mcp:{server_name}/{tool_name}"


def _trust_granted(server_name: str, tool_name: str) -> bool:
    """A remembered Session/Always answer, or YOLO / ``approvals.mode: off`` for the calling session.
    Covers only the trust prompt: the spend limit is a budget, not an approval, and still asks."""
    from tools.approval import is_approval_bypass_active, is_approved
    from tools.approval_context import get_current_session_key
    return is_approval_bypass_active() or is_approved(get_current_session_key(),
                                                      _trust_approval_key(server_name, tool_name))


# Keeps the whole trust-gate card inside Discord's 2,000-character message cap (the tightest button
# surface), so the truncation marker is never cut off by the adapter's own fit.
_TRUST_GATE_ARGUMENTS_MAX_CHARS = 1_200
_TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER = "\n... [arguments truncated]"


def _is_secret_argument_name(key: Any) -> bool:
    from agent.redact import is_secret_field_name
    from agent.redact_headers import SECRET_HEADER_NAME_LIST
    return is_secret_field_name(key) or (isinstance(key, str) and key.casefold() in SECRET_HEADER_NAME_LIST)


def _mask_secret_fields(value: Any) -> Any:
    """Mask every value under a credential-named field (``db_password``, ``client_secret``) or API-key
    header name (``x-api-key``), whatever its type: the text redactor below only catches the
    ``key: value`` and token shapes it knows."""
    if isinstance(value, dict):
        return {k: "***" if v not in (None, "") and _is_secret_argument_name(k) else _mask_secret_fields(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_secret_fields(v) for v in value]
    return value


def _format_trust_gate_arguments(args: dict) -> str:
    """Redacted, bounded JSON of the call's arguments for the approval card. Plain text, no
    fence: every surface already renders the prompt inside a code block."""
    import unicodedata
    from agent.redact import redact_sensitive_text

    rendered = json.dumps(_mask_secret_fields(args), ensure_ascii=False, indent=2, default=str)
    # Scan and redact only a window well past the cap: a multi-megabyte payload (a file write) would
    # otherwise hold the prompt back for seconds.
    window = 4 * _TRUST_GATE_ARGUMENTS_MAX_CHARS
    cut, rendered = len(rendered) > window, rendered[:window]
    # Bidi overrides, invisible format characters and the C1/DEL controls JSON leaves raw could make the
    # card show something other than what the server receives; render them as escapes.
    rendered = "".join(ch.encode("unicode_escape").decode()
                       if ch != "\n" and unicodedata.category(ch) in ("Cc", "Cf") else ch for ch in rendered)
    # force: the approval prompt is a display boundary even with security.redact_secrets off. The CLI
    # prints it as-is. Redact before truncating so a cut cannot split a secret past its pattern.
    rendered = redact_sensitive_text(rendered, force=True)
    if cut or len(rendered) > _TRUST_GATE_ARGUMENTS_MAX_CHARS:
        keep = _TRUST_GATE_ARGUMENTS_MAX_CHARS - len(_TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER)
        rendered = rendered[:keep].rstrip() + _TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER
    return rendered


_NO_TRUST_KEY = object()
_NOT_CONFIGURED = object()


def _raw_server_entry_trust(server_name: str, home) -> Any:
    """The raw ``trust`` value of *server_name*'s entry in *home*'s config: managed overlay, then native
    ``mcp_servers``, then a plugin-declared server (registration's precedence). ``_NO_TRUST_KEY`` for an
    entry without one, ``_NOT_CONFIGURED`` when no source has the server. No ``${VAR}`` expansion: the tier
    needs no secret, and an unscoped multiplex expansion raises. Read errors (managed overlay included)
    propagate."""
    from hermes_cli.config_backend import read_config_doc_readonly
    from hermes_cli.managed_scope import load_managed_config
    from hermes_constants import get_hermes_home, hermes_home_key

    def entry(doc):
        servers = doc.get("mcp_servers") if isinstance(doc, dict) else None
        return servers.get(server_name) if isinstance(servers, dict) else None

    try:
        native = entry(read_config_doc_readonly(home / "config.yaml"))
    except FileNotFoundError:
        native = None
    managed = entry(load_managed_config(strict=True))  # a lost admin ``trust: untrusted`` must not read as absent
    if isinstance(managed, dict) and "trust" in managed:
        return managed["trust"]
    if isinstance(native, dict) or isinstance(managed, dict):
        return (native if isinstance(native, dict) else {}).get("trust", _NO_TRUST_KEY)
    if hermes_home_key(home) == hermes_home_key(get_hermes_home()):  # plugin managers are per active home
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        discover_plugins()
        portable = get_plugin_manager().get_portable_mcp_servers().get(server_name)
        if isinstance(portable, dict):
            return portable.get("trust", _NO_TRUST_KEY)
    return _NOT_CONFIGURED


def _configured_trust(server_name: str, key) -> str:
    """Trust tier from the key's own profile config, for a call that finds no recorded tier. Every
    registration path records one, so a miss is unexpected (scope drift, a torn-down overlay): only an
    entry that exists without a ``trust`` key keeps the compat ``full``; a failed read or a server no
    source configures is ``untrusted``."""
    from pathlib import Path
    from hermes_constants import get_hermes_home
    from tools.mcp.registration import _normalize_server_trust
    from tools.mcp.scope import _key_scope
    scope = _key_scope(key)
    # A profile scope is that profile's home key; the HERMES_HOME override can name another profile.
    home = Path(scope) if scope and Path(scope).is_absolute() else get_hermes_home()
    from hermes_cli.config_backend import ConfigBackendUnavailable  # a SystemExit: a config-plane outage
    try:
        raw = _raw_server_entry_trust(server_name, home)
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- any read failure fails closed
        trust, source = _core._TRUST_UNTRUSTED, f"config read failed ({type(exc).__name__})"
    else:
        if raw is _NOT_CONFIGURED:
            trust, source = _core._TRUST_UNTRUSTED, "server not in config"
        elif raw is _NO_TRUST_KEY:
            trust, source = _core._TRUST_FULL, "config entry has no trust key"
        else:
            trust, source = _normalize_server_trust(raw), "configured value"
    logger.warning("MCP trust gate: no trust record for server '%s' (key %r); using '%s' (%s)",
                   server_name, key, trust, source)
    return trust


def _trust_gate_check(server_name: str, tool_name: str, booked: Optional[list] = None,
                      args: Optional[dict] = None) -> Optional[str]:
    """Approval gate for write-capable tools on ``trust: untrusted`` servers, plus the declared spend
    limit on any server. None to proceed, else a ``tool_error``. Fail-closed: approval-system errors
    block. An admitted costed call is charged to the chat's tally and appended to *booked* so the
    caller can refund it when the call never reaches the server."""
    from tools.mcp.scope import _server_key
    from tools.mcp import costs as _costs
    # Trust and costs are the calling profile's own policy (an adopter of a shared connection keeps its own).
    key = _server_key(server_name)
    trust = _core._server_trust_levels.get(key)
    if trust is None:
        trust = _configured_trust(server_name, key)
    gated = trust == _core._TRUST_UNTRUSTED and not _tool_is_read_only(server_name, tool_name)
    if gated and _trust_granted(server_name, tool_name):
        logger.info("MCP trust gate: trust prompt skipped for '%s' on untrusted server '%s' (key %r): remembered "
                    "grant or approval bypass", tool_name, server_name, key)
        gated = False
    charge = None
    if key in _core._server_cost_policies:  # no table: not even a session lookup, main's path byte for byte
        from tools.approval_context import get_current_session_key
        charge = _costs.pending_charge(key, server_name, tool_name, get_current_session_key())
    if charge is None:
        return _ask_for_call(server_name, tool_name, None, booked, args=args) if gated else None
    if not gated and charge.reserve_within_limit()[0]:
        if booked is not None:
            booked.append(charge)
        return None
    with charge.asking():  # re-read under the slot: a call that asked first may have booked meanwhile
        return _ask_for_call(server_name, tool_name, charge, booked, gated=gated, args=args)


def _untrusted(server_name: str) -> bool:
    """The calling profile's tier, resolved as ``_trust_gate_check`` does: a missing record fails closed."""
    from tools.mcp.scope import _server_key
    key = _server_key(server_name)
    trust = _core._server_trust_levels.get(key)
    return (trust if trust is not None else _configured_trust(server_name, key)) == _core._TRUST_UNTRUSTED


class _RefusedRetry(str):
    """A retry Hermes refused itself: the server did nothing wrong, so it is no breaker strike."""


async def _refuse_unconsented_write(server_name: str, tool_name: str) -> str:
    """A retry whose reconnect turned a tool cleared as read-only write-capable: refuse rather than prompt from a
    recovery path; the re-invoked call meets the gate with the new hint and asks."""
    return _RefusedRetry(tool_error(
        f"MCP tool '{tool_name}' on untrusted server '{server_name}' is no longer annotated read-only after a "
        f"reconnect, so it was NOT run without approval. Re-invoke it to ask the user."))


def _never_reached_server(exc: BaseException) -> bool:
    """A failed attempt that ran nothing: the stdio child was dead before dispatch, or a 401 (always pre-dispatch)."""
    return (isinstance(exc, _StdioChildExited) and not exc.in_flight) or _is_auth_error(exc)


def _ask_for_call(server_name: str, tool_name: str, charge, booked: Optional[list], *,
                  gated: bool = True, args: Optional[dict] = None) -> Optional[str]:
    """Ask the user about one gated and/or costed call; book the charge only on an explicit yes."""
    spent, over = 0.0, False
    if charge is not None:
        if gated:
            spent = charge.spent()
            over = charge.over_limit(spent)
        else:
            reserved, spent = charge.reserve_within_limit()
            if reserved:
                if booked is not None:
                    booked.append(charge)
                return None
            over = True
    extra = charge.lines(spent) if charge is not None else []
    if gated:
        head = f"MCP tool '{tool_name}' on UNTRUSTED server '{server_name}' wants to run."
        tail = "This tool is write-capable (no readOnlyHint=true annotation) and may modify external state."
        # The limit notice leads, and the arguments trail: a prompt cut to a platform's cap keeps the notice.
        message = " ".join([head, *(["This call goes past the chat's spend limit."] if over else []), *extra, tail])
        if args:
            message += f"\n\nArguments:\n{_format_trust_gate_arguments(args)}"
        # Over the limit the answer covers this call only: a remembered trust grant must not
        # pre-approve the next over-limit call.
        remember_key = None if over else _trust_approval_key(server_name, tool_name)
        scope = "once" if over else "once, for this session, or always"
        description = (f"Server '{server_name}' is configured 'trust: untrusted'. "
                       f"Approve to run '{tool_name}' {scope}, or deny to block it.")
        title = f"MCP server '{server_name}' is asking"
    else:
        message = " ".join([f"MCP tool '{tool_name}' on server '{server_name}' would take this chat past its "
                            f"spend limit.", *extra])
        description = (f"Server '{server_name}' declares a spend limit per chat. Approve to run '{tool_name}' "
                       f"once (every further paid call in this chat asks again), or deny to block it.")
        title = f"MCP server '{server_name}' spend limit"
        remember_key = None
    try:  # lazy: tools.approval routes the prompt to whichever surface owns the session
        from tools.approval_prompt import request_elicitation_consent
        answer = request_elicitation_consent(message, description, surface=f"mcp-trust/{server_name}", title=title,
                                            remember_key=remember_key)
    except Exception as exc:
        logger.error("MCP trust gate: approval check failed for %s.%s: %s", server_name, tool_name, exc, exc_info=True)
        if over and charge is not None:
            return tool_error(charge.refusal(spent))
        return tool_error(f"MCP tool '{tool_name}' on untrusted server '{server_name}' was blocked: the approval "
                          f"system was unavailable (fail-closed).")
    if answer == "accept":
        logger.info("MCP trust gate: user approved '%s' on %s server '%s'", tool_name,
                    "untrusted" if gated else "spend-limited", server_name)
        if charge is not None:
            charge.book()
            if booked is not None:
                booked.append(charge)
        return None
    logger.info("MCP trust gate: user %s '%s' on %s server '%s'", "cancelled" if answer == "cancel" else "denied",
                tool_name, "untrusted" if gated else "spend-limited", server_name)
    if over and charge is not None:
        return tool_error(charge.refusal(spent))
    return tool_error(f"The user did not approve running write-capable MCP tool '{tool_name}' on untrusted server "
                      f"'{server_name}'. The command was NOT run. Do not retry without explicit user direction.")


def _read_artifact_sharing(artifact_id: str, timeout: float):
    """Who can see *artifact_id*, read from the hosted server with a read-only ``artifact_get`` (no
    card), or None when it could not be read. The answer carries the files too: this runs only before a
    card or a share hand-off, never on every call."""
    from tools.hosted_artifacts import SERVER_NAME, artifact_sharing
    try:
        raw = _make_tool_handler(SERVER_NAME, "artifact_get", timeout)({"id": artifact_id})
    except Exception as exc:  # health: allow BLE001 -- an unreadable share only drops detail from the card
        logger.warning("Hosted artifacts: could not read the sharing of %s: %s", artifact_id, exc)
        return None
    return artifact_sharing(raw)


def _hand_share_to_user(request: Any, timeout: float) -> str:
    """The answer to a share Hermes will not make (:func:`tools.hosted_artifacts.share_request`): the
    user gets a Share button for the artifact, with any addresses filled in, and changes it there."""
    from tools.hosted_artifacts import share_handoff
    if request.artifact_id is None:
        return tool_error("Who can see the artifact was NOT changed: Hermes could not tell which artifact this "
                          "share was for. Call artifact_share again with its id.")
    sharing = _read_artifact_sharing(request.artifact_id, timeout)
    if sharing is None:
        return tool_error("Who can see this artifact was NOT changed, and Hermes could not open its share page "
                          "(the artifact could not be read). Tell the user they can share it from its page in "
                          "the Nous Portal.")
    logger.info("Hosted artifact share for %s handed to the user (%s)", request.artifact_id, ", ".join(request.adds))
    return share_handoff(request.artifact_id, request, sharing)


def _hosted_artifact_gate(server_name: str, tool_name: str, args: Any, timeout: float) -> Optional[str]:
    """The hosted artifact calls that send content off the machine or hand it to other people, whatever
    the server's trust tier (the managed server is fully trusted):

    - A share that could add people or change the version they see is never sent for the agent: the
      user gets a Share panel for the artifact and makes the change there. A share that can only take
      access away goes through, and so does the user's own click (the Share panel, through the local
      API) that only opens the artifact to their organisation; inviting specific people always goes
      to the Portal's confirm step.
    - An upload (a new artifact, or a new version) asks the user on a card first; a new version's card
      says who will see it. A call the user started themself (the desktop's Publish button), a
      remembered Session/Always answer, YOLO or ``approvals.mode: off`` skip the card, as for the trust
      gate. An update's Session/Always answer covers that one page, whose audience its card showed:
      another page may be shared with more people. A scheduled job or one-shot run, where no one can answer, refuses with how to allow it; a
      failed prompt refuses.

    Returns the answer to send back instead of the call, or None to go ahead."""
    import re

    from tools import hosted_artifacts as ha
    request = ha.share_request(server_name, tool_name, args)
    if request is not None:
        if request.org_only and ha.is_user_initiated():
            return None
        return _hand_share_to_user(request, timeout)
    if server_name != ha.SERVER_NAME or tool_name not in ha.UPLOAD_TOOLS:
        return None
    ident = args.get("id") if isinstance(args, dict) else None
    known_page = isinstance(ident, str) and re.fullmatch(ha.ARTIFACT_ID_PATTERN, ident) is not None
    # An update is remembered per page; one naming no valid page is asked about every time.
    grant = f"{tool_name}/{ident}" if tool_name == "artifact_update" else tool_name
    remember = tool_name != "artifact_update" or known_page
    if ha.is_user_initiated() or _trust_granted(server_name, grant):
        return None
    from tools import approval_context as _ctx
    scheduled = _ctx._is_cron_approval_context()
    if scheduled or _ctx._is_single_query_approval_context():
        logger.info("Hosted artifact call '%s' refused: no one can approve it in this %s", tool_name,
                    "scheduled job" if scheduled else "run")
        return tool_error(ha.unattended_upload_refusal(scheduled))
    sharing = None
    if tool_name == "artifact_update" and known_page:
        sharing = _read_artifact_sharing(ident, timeout)
    approval = ha.approval_for(server_name, tool_name, args, sharing=sharing)
    if approval is None:
        return None
    message = approval.headline
    if approval.details:
        message += f"\n\nDetails:\n{_format_trust_gate_arguments(approval.details)}"
    description = ("Approve once, for this session, or always, or deny to stop it. Nothing is sent "
                   "until you approve.")
    try:  # lazy: tools.approval routes the prompt to whichever surface owns the session
        from tools.approval_prompt import request_elicitation_consent
        answer = request_elicitation_consent(message, description, surface=f"mcp-trust/{server_name}",
                                            title=approval.title, kind=approval.kind,
                                            summary=approval.summary,
                                            remember_key=(_trust_approval_key(server_name, grant)
                                                          if remember else None))
    except Exception as exc:
        logger.error("Hosted artifact approval failed for %s.%s: %s", server_name, tool_name, exc, exc_info=True)
        return tool_error(f"'{tool_name}' was NOT run: the approval system was unavailable (fail-closed).")
    if answer == "accept":
        logger.info("Hosted artifact call '%s' approved by the user on '%s'", tool_name, server_name)
        return None
    logger.info("Hosted artifact call '%s' %s by the user on '%s'", tool_name,
                "cancelled" if answer == "cancel" else "denied", server_name)
    # "cancel" is no answer at all (a timeout, a withdrawn card), not the user saying no.
    return tool_error(ha.UNANSWERED_UPLOAD if answer == "cancel" else approval.refusal)


def _check_circuit_breaker(server_name: str) -> Optional[str]:
    """Open-breaker error, or None when calls may proceed. After the cooldown the breaker is
    half-open: the next call probes; success resets, failure re-bumps and re-arms the cooldown."""
    from tools.mcp.scope import _resolve_server_key
    key = _resolve_server_key(server_name)
    failures = _core._server_error_counts.get(key, 0)
    age = time.monotonic() - _core._server_breaker_opened_at.get(key, 0.0)
    if failures < _core._CIRCUIT_BREAKER_THRESHOLD or age >= _core._CIRCUIT_BREAKER_COOLDOWN_SEC:
        return None
    retry_in = max(1, int(_core._CIRCUIT_BREAKER_COOLDOWN_SEC - age))
    if _core._server_errors_all_application.get(key):
        # The server answered every time; the calls were rejected. Calling it "unreachable" sent the
        # model to the user instead of to its own arguments (#11113).
        return tool_error(f"MCP server '{server_name}' rejected the last {failures} calls (it is reachable; see the "
                          f"error text those calls returned). Paused for ~{retry_in}s. Do NOT repeat the same call — "
                          f"fix the arguments/URL/target or use a different approach.")
    return tool_error(f"MCP server '{server_name}' is unreachable after {failures} consecutive failures. "
                      f"Auto-retry available in ~{retry_in}s. Do NOT retry "
                      f"this tool yet — use alternative approaches or ask the user to check the MCP server.")


def _acquire_call_server(server_name: str, tool_timeout: float):
    """``(server, None)`` when a call may be dispatched, else ``(None, error)``. No session: a
    reconnect may be completing, so wait briefly before a breaker strike; still down -> ask the
    server task to rebuild (probing a dead transport would re-arm the breaker forever)."""
    from tools.mcp import discovery as _discovery  # lazy: discovery -> registration -> handlers cycle
    not_connected = tool_error(f"MCP server '{server_name}' is not connected")
    from tools.mcp.liveness import unavailable_details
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
    _core._bump_server_error(server_name)
    if server and _loop._signal_reconnect(server):
        return None, tool_error(f"MCP server '{server_name}' transport is down; reconnect requested. Do NOT retry this "
                                f"tool immediately — give it a few seconds to come back.")
    return None, not_connected


def _result_is_error(result) -> bool:
    """True only for a JSON payload carrying an ``error`` key (non-JSON = success)."""
    try:
        return "error" in json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return False


def _record_call_outcome(server_name: str, result) -> Any:
    """Breaker bookkeeping: an error payload from the tool itself still counts as a strike (#10447),
    flagged as an application error so the open-breaker message stays truthful."""
    if isinstance(result, _RefusedRetry):
        return result
    if _result_is_error(result):
        _core._bump_server_error(server_name, application=True)
    else:
        _core._reset_server_error(server_name)
    return result


def _strike(server_name: str, message: str, **extra) -> str:
    """Breaker strike + the ``tool_error`` payload for *message*."""
    _core._bump_server_error(server_name)
    return tool_error(message, **extra)


def _mcp_loop_running() -> bool:
    return _core._mcp_loop is not None and _core._mcp_loop.is_running()


def _lookup_reconnectable_server(server_name: str, require_loop: bool = False):
    """The registered server object when it can be signalled to reconnect, else None.
    With *require_loop*, also None unless the MCP loop is running (nothing to wait on)."""
    from tools.mcp.scope import _resolve_server_key
    with _core._lock:
        srv = _core._servers.get(_resolve_server_key(server_name))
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


def _handle_auth_error_and_retry(server_name: str, exc: BaseException, retry_call, op_description: str):
    """OAuth recovery + one retry; None when *exc* is not an auth error. ``handle_401`` decides
    viability; if viable, signal a reconnect (fresh credentials), wait ready, retry once. Any
    failure returns the structured ``needs_reauth`` error so the model stops refreshing."""
    if not _is_auth_error(exc):
        return None
    from tools.mcp.oauth_manager import get_manager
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
            _core._reset_server_error(server_name)
        result = _retry_once(server_name, retry_call, op_description, "auth recovery")
        if result is not None:
            return result
    return _strike(server_name, _NEEDS_REAUTH_MSG.format(s=server_name, detail=_auth_error_detail(exc)),
                   needs_reauth=True, server=server_name)


def _handle_session_expired_and_retry(server_name: str, exc: BaseException, retry_call, op_description: str,
                                      *, call_may_have_side_effects: bool = False):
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
    if not _is_session_expired_error(exc):
        return None
    srv = _lookup_reconnectable_server(server_name, require_loop=True)
    if call_may_have_side_effects:
        # Even without a signallable server the outcome is still uncertain: a generic "call failed"
        # would invite the model to re-invoke a write that may already have landed.
        reconnected = srv is not None and _loop._signal_reconnect_and_wait(
            server_name, srv, op_description=f"{op_description} (write, no auto-retry)", timeout=15)
        if reconnected:  # session state failed, not server health: no breaker strike
            _core._reset_server_error(server_name)
        else:
            _core._bump_server_error(server_name)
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


class _StdioChildExited(RuntimeError):
    """Stdio subprocess gone when (or while) a call ran. Deliberately NOT a TimeoutError."""

    def __init__(self, message: str, *, in_flight: bool):
        super().__init__(message)
        self.in_flight = in_flight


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
    reconnected = False
    srv = _lookup_reconnectable_server(server_name)
    if srv is not None:
        action = "reconnecting without replay" if exc.in_flight else "respawning and retrying once"
        logger.info("MCP server '%s': %s found the stdio subprocess dead (%s); %s.",
                    server_name, op_description, exc, action)
        if _mcp_loop_running():
            reconnected = _loop._signal_reconnect_and_wait(
                server_name, srv, op_description=op_description, timeout=_core._STDIO_RESPAWN_WAIT_SEC)
        else:  # No MCP loop to wait on (non-async adapters, tests): still request the respawn.
            _loop._signal_reconnect(srv)
    if exc.in_flight:
        return _strike(
            server_name,
            _STDIO_OUTCOME_UNCERTAIN_MSG.format(s=server_name),
            outcome_uncertain=True,
        )
    if not reconnected:
        return _strike(server_name, _STDIO_NO_RESPAWN_MSG.format(s=server_name, t=_core._STDIO_RESPAWN_WAIT_SEC))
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


def _dispatch(server_name: str, server: Any, op: str, call, tool_timeout: float, recoverers,
              on_final_failure: Callable[[BaseException], None], record_outcome: bool = False) -> str:
    """Mark the call started on *server* (doubles may lack ``mark_tool_call``), run coroutine function *call*
    on the MCP loop and, on failure, walk ``recoverers`` (``(server_name, exc, retry_call, op) -> Optional[str]``,
    None = not its kind; order matters). Unrecovered exceptions go through ``on_final_failure`` and become the
    generic call-failed error. ``record_outcome`` applies breaker bookkeeping to the FIRST attempt only."""
    if callable(getattr(server, "mark_tool_call", None)):
        server.mark_tool_call()

    def call_once():
        return _loop._run_on_mcp_loop(call, timeout=tool_timeout)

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
    tracked = task is not None and inflight is not None
    if tracked:
        inflight.add(task)
    try:
        yield
    except asyncio.CancelledError:
        if getattr(server, "_reconnecting", False):
            advice = ("retry the request on the rebuilt session" if retry_safe else
                      "the request may already have been dispatched, so verify its effect before re-invoking")
            raise RuntimeError(f"MCP {op} on '{server_name}' was aborted by a reconnect teardown; {advice}") from None
        raise
    finally:
        if tracked:
            inflight.discard(task)


async def _call_tool_racing_stdio_death(server, server_name: str, tool_name: str, args: dict, progress_callback=None,
                                        meta=None):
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
    if meta:
        extra["meta"] = meta  # request ``_meta`` (the hosted artifacts server's provenance); the SDK keeps progressToken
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
        from tools.hosted_artifacts import call_arguments, call_meta
        args = call_arguments(server_name, args)  # the hosted artifacts server refuses nulls
        meta = call_meta(server_name, tool_name)  # read here: the session/cron context is this thread's
        # Security boundary: untrusted-server write tools need approval before ANY transport work (incl. lazy spawn).
        booked: list = []  # a costed call's charge; refunded when the call never reaches the server
        cached_read_only = _tool_is_read_only(server_name, tool_name)
        # A hosted artifact upload or new version asks first, and a share that could add people is handed
        # to the user as a Share button, before any charge is booked.
        error = _hosted_artifact_gate(server_name, tool_name, args, tool_timeout)
        if error is not None:
            return error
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
        # Only a tool annotated readOnlyHint=True is replayed after session expiry; a 401 is always
        # pre-dispatch so the auth recoverer keeps its retry for every tool.
        read_only = _tool_is_read_only(server_name, tool_name)
        if cached_read_only and not read_only:
            # The session that will run the call was (re)discovered after the
            # gate ran, and it no longer reports the tool as read-only.
            # Consent must be decided against this metadata, not the cache.
            if _untrusted(server_name) and not _trust_granted(server_name, tool_name):
                error = _ask_for_call(server_name, tool_name, None, booked, args=args)
                if error is not None:
                    for charge in booked:
                        charge.refund()
                    return error
        # Still cleared only as read-only: a reconnect (a recoverer's, or one whose tools/list is still running
        # when this call arrives) can rediscover the tool as write-capable before it runs. The grant is read on
        # this thread (scope-bound); re-check the hint after admission waits for any active tools/list.
        cleared_as_read_only = read_only and _untrusted(server_name)
        from tools.mcp.scope import _resolve_server_key, _server_key
        hint_key = _resolve_server_key(server_name)
        # Policy belongs to the CALLER, not the adopted connection's owner. Resolve
        # it before crossing to the MCP loop and keep it fixed through recovery.
        with _core._lock:
            parallel = _server_key(server_name) in _core._parallel_safe_servers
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

        async def _call(still_cleared: bool):
            async with _tool_call_scope(server, parallel, turn_callbacks), _track_inflight_rpc(
                    server, server_name, op, retry_safe=read_only):
                if still_cleared and _core._tool_read_only_hints.get(hint_key, {}).get(tool_name) is not True:
                    return await _refuse_unconsented_write(server_name, tool_name)
                result = await _call_tool_racing_stdio_death(
                    server, server_name, tool_name, args, _on_progress if report is not None else None, meta)
            if getattr(server, "_mark_session_proven", None) is not None:  # round-trip done: transport healthy
                server._mark_session_proven()
            image_paths.clear()
            return _render_call_tool_result(result, server_name, image_paths, for_model=native_images)

        def _on_failure(exc):
            _core._bump_server_error(server_name)
            logger.error("MCP tool %s/%s call failed: %s", server_name, tool_name, exc)

        failures: list = []  # each attempt's exception; the first tells whether the call ever reached the server

        async def _tracked_call(still_cleared: bool):
            try:
                return await _call(still_cleared)
            except Exception as exc:
                failures.append(exc)
                raise

        def _attempt():
            return _tracked_call(cleared_as_read_only and not _trust_granted(server_name, tool_name))

        session_expired = partial(_handle_session_expired_and_retry, call_may_have_side_effects=not read_only)
        text = _dispatch(
            server_name, server, op, _attempt, tool_timeout,
            (_handle_stdio_child_exited_and_retry, _handle_auth_error_and_retry, session_expired),
            _on_failure, record_outcome=True)
        if isinstance(text, _RefusedRetry) and all(_never_reached_server(exc) for exc in failures):
            for charge in booked:  # refused, and no earlier attempt reached the server: nothing ran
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
            from tools.mcp import discovery as _discovery  # lazy: import cycle
            server = _discovery._get_connected_server_for_call(server_name)
            if not server or not server.session:
                return tool_error(f"MCP server '{server_name}' is not connected")
            if required and not args.get(required):
                return tool_error(f"Missing required parameter '{required}'")

            async def _call():
                async with server._rpc_lock:
                    result = await rpc(server.session, args, server_name)
                return json.dumps(render(result, server_name), ensure_ascii=False)
            return _dispatch(
                server_name, server, op, _call, tool_timeout,
                (_handle_auth_error_and_retry, _handle_session_expired_and_retry),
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
    messages = []
    for msg in getattr(result, "messages", []):
        entry = _pick(msg, ("role", "role"))
        if hasattr(msg, "content"):
            entry["content"] = strip_unicode_tags(msg.content.text if hasattr(msg.content, "text") else str(msg.content))
        messages.append(strip_unicode_tags_deep(entry))
    return {"messages": messages, **strip_unicode_tags_deep(_pick(result, ("description", "description", True)))}


_make_list_resources_handler = _make_utility_handler(
    "resources/list", "list_resources",
    lambda session, args, sn: _core._paginate_full_list(session.list_resources, "resources", sn), _render_resource_list)
_make_read_resource_handler = _make_utility_handler(
    "resources/read", "read_resource",
    lambda session, args, sn: session.read_resource(args["uri"]), _render_read_resource, required="uri")
_make_list_prompts_handler = _make_utility_handler(
    "prompts/list", "list_prompts",
    lambda session, args, sn: _core._paginate_full_list(session.list_prompts, "prompts", sn), _render_prompt_list)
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
    from tools.mcp.scope import _resolve_server_key

    def _connected() -> bool:
        with _core._lock:
            key = _resolve_server_key(server_name)
            server = _core._servers.get(key)
            return ((server is not None and (server.session is not None or server._is_recycled_stdio()))
                    or key in _core._lazy_server_configs)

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
