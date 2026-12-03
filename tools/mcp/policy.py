"""Fail-closed MCP call policy: trust gating, approval formatting, retry safety, and circuit breaker."""

from __future__ import annotations

import json
import logging
import time
import unicodedata
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from approval.context import get_current_session_key
from approval.gate import is_approval_bypass_active, is_approved
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import get_hermes_home, hermes_home_key
from tools.mcp.errors import _is_auth_error
from tools.mcp.state import _AdmissionLapsed, _core, _key_scope, _resolve_server_key, _server_key
from tools.registry import tool_error

logger = logging.getLogger("tools.mcp.client")

_TRUST_GATE_ARGUMENTS_MAX_CHARS = 1_200
_TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER = "\n... [arguments truncated]"
_NO_TRUST_KEY = object()
_NOT_CONFIGURED = object()


class RetrySafety(str, Enum):
    PRE_DISPATCH = "pre_dispatch"
    SAFE_READ_ONLY = "safe_read_only"
    UNSAFE_NO_REPLAY = "unsafe_no_replay"


class _RefusedRetry(str):
    pass


class _StdioChildExited(RuntimeError):
    def __init__(self, message: str, *, in_flight: bool = False):
        super().__init__(message)
        self.in_flight = in_flight


def _raw_tool_read_only_hint(server_name: str, tool_name: str) -> bool:
    return _core._tool_read_only_hints.get(_resolve_server_key(server_name), {}).get(tool_name) is True


def _untrusted(server_name: str) -> bool:
    key = _server_key(server_name)
    trust = _core._server_trust_levels.get(key)
    return (trust if trust is not None else _configured_trust(server_name, key)) == _core._TRUST_UNTRUSTED


def _tool_is_read_only(server_name: str, tool_name: str) -> bool:
    if _untrusted(server_name):
        return False
    return _raw_tool_read_only_hint(server_name, tool_name)


def _never_reached_server(exc: BaseException) -> bool:
    return (
        (isinstance(exc, _StdioChildExited) and not exc.in_flight)
        or isinstance(exc, _AdmissionLapsed)
        or _is_auth_error(exc)
    )


def classify_retry_safety(server_name: str, tool_name: str, *, exc: BaseException | None = None) -> RetrySafety:
    if exc is not None and _never_reached_server(exc):
        return RetrySafety.PRE_DISPATCH
    if _tool_is_read_only(server_name, tool_name):
        return RetrySafety.SAFE_READ_ONLY
    return RetrySafety.UNSAFE_NO_REPLAY


def _trust_approval_key(server_name: str, tool_name: str) -> str:
    return f"mcp:{server_name}/{tool_name}"


def _trust_granted(server_name: str, tool_name: str) -> bool:
    return is_approval_bypass_active() or is_approved(
        get_current_session_key(), _trust_approval_key(server_name, tool_name)
    )


def _is_secret_argument_name(key: Any) -> bool:
    from agent.redact import is_secret_field_name
    from agent.redact_headers import SECRET_HEADER_NAME_LIST

    return is_secret_field_name(key) or (isinstance(key, str) and key.casefold() in SECRET_HEADER_NAME_LIST)


def _mask_secret_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: "***" if v not in (None, "") and _is_secret_argument_name(k) else _mask_secret_fields(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_mask_secret_fields(v) for v in value]
    return value


def _format_trust_gate_arguments(args: dict) -> str:
    from agent.redact import redact_sensitive_text

    rendered = json.dumps(_mask_secret_fields(args), ensure_ascii=False, indent=2, default=str)
    window = 4 * _TRUST_GATE_ARGUMENTS_MAX_CHARS
    cut, rendered = len(rendered) > window, rendered[:window]
    rendered = "".join(
        ch.encode("unicode_escape").decode()
        if ch != "\n" and unicodedata.category(ch) in ("Cc", "Cf")
        else ch
        for ch in rendered
    )
    rendered = redact_sensitive_text(rendered, force=True)
    if cut or len(rendered) > _TRUST_GATE_ARGUMENTS_MAX_CHARS:
        keep = _TRUST_GATE_ARGUMENTS_MAX_CHARS - len(_TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER)
        rendered = rendered[:keep].rstrip() + _TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER
    return rendered


def _raw_server_entry_trust(server_name: str, home: Path) -> Any:
    from hermes_cli.config_backend import read_config_doc_readonly
    from hermes_cli.managed_scope import load_managed_config

    def entry(doc):
        servers = doc.get("mcp_servers") if isinstance(doc, dict) else None
        return servers.get(server_name) if isinstance(servers, dict) else None

    try:
        native = entry(read_config_doc_readonly(home / "config.yaml"))
    except FileNotFoundError:
        native = None
    managed = entry(load_managed_config(strict=True))
    if isinstance(managed, dict) and "trust" in managed:
        return managed["trust"]
    configured = isinstance(native, dict) or isinstance(managed, dict)
    if isinstance(native, dict) and "trust" in native:
        return native["trust"]
    if hermes_home_key(home) == hermes_home_key(get_hermes_home()):
        from hermes_cli.plugins import discover_plugins, get_plugin_manager

        discover_plugins()
        portable = get_plugin_manager().get_portable_mcp_servers().get(server_name)
        if isinstance(portable, dict) and ("trust" in portable or not configured):
            return portable.get("trust", _NO_TRUST_KEY)
    return _NO_TRUST_KEY if configured else _NOT_CONFIGURED


def _configured_trust(server_name: str, key) -> str:
    from tools.mcp.registration import _normalize_server_trust  # health: allow PLC0415 -- avoid registration<->policy cycle

    scope = _key_scope(key)
    home = Path(scope) if scope and Path(scope).is_absolute() else get_hermes_home()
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
    logger.warning("MCP trust gate: no trust record for server '%s' (key %r); using '%s' (%s)", server_name, key, trust, source)
    return trust


def _ask_for_call(
    server_name: str, tool_name: str, charge, booked: Optional[list], *, gated: bool = True, args: Optional[dict] = None
) -> Optional[str]:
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
        tail = (
            "Server-declared readOnlyHint=true is ignored on untrusted servers; this tool may modify external state."
            if _raw_tool_read_only_hint(server_name, tool_name)
            else "This tool is write-capable (no readOnlyHint=true annotation) and may modify external state."
        )
        message = " ".join([head, *(["This call goes past the chat's spend limit."] if over else []), *extra, tail])
        if args:
            message += f"\n\nArguments:\n{_format_trust_gate_arguments(args)}"
        remember_key = None if over else _trust_approval_key(server_name, tool_name)
        scope = "once" if over else "once, for this session, or always"
        description = f"Server '{server_name}' is configured 'trust: untrusted'. Approve to run '{tool_name}' {scope}, or deny to block it."
        title = f"MCP server '{server_name}' is asking"
    else:
        message = " ".join([f"MCP tool '{tool_name}' on server '{server_name}' would take this chat past its spend limit.", *extra])
        description = f"Server '{server_name}' declares a spend limit per chat. Approve to run '{tool_name}' once (every further paid call in this chat asks again), or deny to block it."
        title = f"MCP server '{server_name}' spend limit"
        remember_key = None
    try:
        from approval.prompt import request_elicitation_consent

        answer = request_elicitation_consent(message, description, surface=f"mcp-trust/{server_name}", title=title, remember_key=remember_key)
    except Exception as exc:
        logger.error("MCP trust gate: approval check failed for %s.%s: %s", server_name, tool_name, exc, exc_info=True)
        if over and charge is not None:
            return tool_error(charge.refusal(spent))
        return tool_error(
            f"MCP tool '{tool_name}' on untrusted server '{server_name}' was blocked: the approval system was unavailable (fail-closed)."
        )
    if answer == "accept":
        logger.info("MCP trust gate: user approved '%s' on %s server '%s'", tool_name, "untrusted" if gated else "spend-limited", server_name)
        if charge is not None:
            charge.book()
            if booked is not None:
                booked.append(charge)
        return None
    logger.info("MCP trust gate: user %s '%s' on %s server '%s'", "cancelled" if answer == "cancel" else "denied", tool_name, "untrusted" if gated else "spend-limited", server_name)
    if over and charge is not None:
        return tool_error(charge.refusal(spent))
    return tool_error(
        f"The user did not approve running write-capable MCP tool '{tool_name}' on untrusted server '{server_name}'. The command was NOT run. Do not retry without explicit user direction."
    )


def _trust_gate_check(server_name: str, tool_name: str, booked: Optional[list] = None, args: Optional[dict] = None) -> Optional[str]:
    from tools.mcp import costs as _costs

    key = _server_key(server_name)
    trust = _core._server_trust_levels.get(key)
    if trust is None:
        trust = _configured_trust(server_name, key)
    gated = trust != _core._TRUST_FULL
    if gated and _trust_granted(server_name, tool_name):
        logger.info("MCP trust gate: trust prompt skipped for '%s' on untrusted server '%s' (key %r): remembered grant or approval bypass", tool_name, server_name, key)
        gated = False
    charge = None
    if key in _core._server_cost_policies:
        from approval.context import get_current_session_key

        charge = _costs.pending_charge(key, server_name, tool_name, get_current_session_key())
    if charge is None:
        return _ask_for_call(server_name, tool_name, None, booked, args=args) if gated else None
    if not gated and charge.reserve_within_limit()[0]:
        if booked is not None:
            booked.append(charge)
        return None
    with charge.asking():
        return _ask_for_call(server_name, tool_name, charge, booked, gated=gated, args=args)


def _check_circuit_breaker(server_name: str) -> Optional[str]:
    key = _resolve_server_key(server_name)
    failures = _core._server_error_counts.get(key, 0)
    age = time.monotonic() - _core._server_breaker_opened_at.get(key, 0.0)
    if failures < _core._CIRCUIT_BREAKER_THRESHOLD or age >= _core._CIRCUIT_BREAKER_COOLDOWN_SEC:
        return None
    retry_in = max(1, int(_core._CIRCUIT_BREAKER_COOLDOWN_SEC - age))
    if _core._server_errors_all_application.get(key):
        return tool_error(
            f"MCP server '{server_name}' rejected the last {failures} calls (it is reachable; see the error text those calls returned). "
            f"Paused for ~{retry_in}s. Do NOT repeat the same call — fix the arguments/URL/target or use a different approach."
        )
    return tool_error(
        f"MCP server '{server_name}' is unreachable after {failures} consecutive failures. "
        f"Auto-retry available in ~{retry_in}s. Do NOT retry this tool yet — use alternative approaches or ask the user to check the MCP server."
    )


def _result_is_error(result) -> bool:
    try:
        return "error" in json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return False


def _record_call_outcome(server_name: str, result) -> Any:
    if isinstance(result, _RefusedRetry):
        return result
    if _result_is_error(result):
        _core._bump_server_error(server_name, application=True)
    else:
        _core._reset_server_error(server_name)
    return result


def _strike(server_name: str, message: str, **extra) -> str:
    _core._bump_server_error(server_name)
    return tool_error(message, **extra)
