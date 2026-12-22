"""Fail-closed MCP call policy: trust gating, approval formatting, retry safety, and circuit breaker."""

from __future__ import annotations

import json
import logging
import math
import threading
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, Token
import time
import unicodedata
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generator, Mapping, Optional

from approval import preapproved
from approval.context import get_current_session_key, is_unattended_call
from approval.gate import is_approval_bypass_active, is_approved
from awareness.outward import ask_before_outward, in_awareness_chat
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import get_hermes_home, hermes_home_key
from tools.mcp import auth as _auth
from tools.mcp.errors import _is_auth_error
from tools.mcp.models import _AdmissionLapsed, _caller_policy_key, _key_scope, _resolve_server_key
from tools.registry import tool_error

logger = logging.getLogger("tools.mcp.client")
from tools.mcp.models import get_runtime_store
_store = get_runtime_store()
from tools.mcp import models as _models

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


class _UndeliverableRead(str):
    """Error result of a call the server answered, whose content this client could not hand a script whole."""


class _StdioChildExited(RuntimeError):
    def __init__(self, message: str, *, in_flight: bool):
        super().__init__(message)
        self.in_flight = in_flight


def _raw_tool_read_only_hint(server_name: str, tool_name: str) -> bool:
    return _store.tool_read_only_hints.get(_resolve_server_key(server_name), {}).get(tool_name) is True


def _untrusted(server_name: str) -> bool:
    key = _caller_policy_key(server_name)
    trust = _store.trust_levels.get(key)
    return (trust if trust is not None else _configured_trust(server_name, key)) == _models._TRUST_UNTRUSTED


def _tool_is_read_only(server_name: str, tool_name: str) -> bool:
    if _untrusted(server_name):
        return False
    return _raw_tool_read_only_hint(server_name, tool_name)


def read_only_tool_names(server_name: str) -> list[str]:
    """The server's tools a read-only call may run (``_tool_is_read_only``), as discovered; none for an
    untrusted server or one not discovered yet."""
    if _untrusted(server_name):
        return []
    hints = _store.tool_read_only_hints.get(_resolve_server_key(server_name), {})
    return sorted(name for name, hint in hints.items() if hint is True)


def _never_reached_server(exc: BaseException) -> bool:
    return (
        (isinstance(exc, _StdioChildExited) and not exc.in_flight)
        or isinstance(exc, _AdmissionLapsed)
        or _is_auth_error(exc)
    )


# Set by a caller that may only run read-only tools (``hermes connectors call``, execute_code's
# ``connector_call``). The handler checks it on the live session, after hooks and the connect.
_READ_ONLY_CALL: ContextVar[bool] = ContextVar("mcp_read_only_call", default=False)
READ_ONLY_REFUSED = "read_only_refused"
# Whether the execute_code cell behind a script read is still running; None when no cell made the call.
_READING_CELL_ACTIVE: ContextVar[Optional[Callable[[], bool]]] = ContextVar("mcp_reading_cell_active", default=None)


@contextmanager
def read_only_call(server_name: Optional[str] = None, *,
                   cell_active: Optional[Callable[[], bool]] = None) -> Generator[None, None, None]:
    """The scope of one script read. With ``server_name`` it is also recorded for the MCP loop, whose tasks
    do not see the ContextVar: hold it over the whole operation (connect, discovery, call, recovery,
    shutdown), and that server's sampling and elicitation requests are refused for its duration, except
    an elicitation during the call itself when the read is attended (not in ``unattended_call``).
    An unattended read also never starts an OAuth sign-in (no browser, no paste prompt), from the connect on:
    the server's task copies this context. It fails as needing ``hermes mcp login``.
    ``cell_active``: the execute_code cell the read answers to; once False, nothing more is asked or charged for it."""
    token = _READ_ONLY_CALL.set(True)
    cell_token = _READING_CELL_ACTIVE.set(cell_active)
    operation = object()
    if server_name is not None:
        with _store.lock:
            _store.script_reads[operation] = _resolve_server_key(server_name)
    try:
        with _auth.suppress_interactive_oauth() if is_unattended_call() else nullcontext():
            yield
    finally:
        with _store.lock:
            _store.script_reads.pop(operation, None)
        _READING_CELL_ACTIVE.reset(cell_token)
        _READ_ONLY_CALL.reset(token)


def script_read_open(server: Any) -> bool:
    """True while any ``read_only_call(server_name)`` is open on this connection."""
    with _store.lock:
        if not _store.script_reads:
            return False
        # Not in the store yet while it first connects: then the connecting scope's own key.
        keys = {key for key, live in _store.servers.items() if live is server} or {_models._server_key(server.name)}
        return not keys.isdisjoint(_store.script_reads.values())


def read_only_call_active() -> bool:
    """Read in the caller's thread: the MCP loop runs ``tools/call`` in its own context."""
    return _READ_ONLY_CALL.get()


def read_only_refusal(server_name: str, tool_name: str, *, trust_only: bool = False, utility: bool = False,
                      active: Optional[bool] = None) -> Optional[str]:
    """The refusal for a read-only-only call to a tool the server does not mark read-only, else None.
    ``trust_only`` decides from the server's configured trust alone (no session needed), so an untrusted
    server is refused before the trust gate asks for an approval that cannot make the call read-only.
    ``utility``: a Hermes-generated utility tool, which has no hint of its own (a native tool of the same
    name may, but it is not what runs), so it is always refused. ``active`` overrides the ContextVar for
    a check made on the MCP loop, where it is not set."""
    if not (_READ_ONLY_CALL.get() if active is None else active):
        return None
    allowed = (False if utility else not _untrusted(server_name) if trust_only
               else classify_retry_safety(server_name, tool_name) is RetrySafety.SAFE_READ_ONLY)
    if allowed:
        return None
    return tool_error(f"{server_name} {tool_name} is not marked read-only (no readOnlyHint: true, or the server is "
                      "trust: untrusted); only read-only tools run here.", **{READ_ONLY_REFUSED: True})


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
    from tools.mcp.handlers import _normalize_server_trust  # health: allow PLC0415 -- avoid registration<->policy cycle

    scope = _key_scope(key)
    home = Path(scope) if scope and Path(scope).is_absolute() else get_hermes_home()
    try:
        raw = _raw_server_entry_trust(server_name, home)
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- any read failure fails closed
        trust, source = _models._TRUST_UNTRUSTED, f"config read failed ({type(exc).__name__})"
    else:
        if raw is _NOT_CONFIGURED:
            trust, source = _models._TRUST_UNTRUSTED, "server not in config"
        elif raw is _NO_TRUST_KEY:
            trust, source = _models._TRUST_FULL, "config entry has no trust key"
        else:
            trust, source = _normalize_server_trust(raw), "configured value"
    logger.warning("MCP trust gate: no trust record for server '%s' (key %r); using '%s' (%s)", server_name, key, trust, source)
    return trust


def _unapproved(message: str) -> str:
    """A call nobody approved. A script read also learns that no retry fixes it."""
    return tool_error(message, **({READ_ONLY_REFUSED: True} if read_only_call_active() else {}))


def _spend_refusal(charge: Charge, spent: float) -> str:
    return _unapproved(charge.refusal(spent))


def reading_cell_active() -> Optional[Callable[[], bool]]:
    """The predicate ``read_only_call`` bound, read in the caller's thread: the MCP loop runs the call elsewhere."""
    return _READING_CELL_ACTIVE.get()


def _ended_cell_refusal(server_name: str, tool_name: str, *,
                        active: Optional[Callable[[], bool]] = None) -> Optional[str]:
    """The refusal of a script read whose execute_code cell has ended, else None. An approval, or the wait for
    another prompt, can outlast the cell: checked after each such wait, before the call is charged. ``active``
    is the predicate the caller captured, for a check made on the MCP loop."""
    if active is None:
        active = _READING_CELL_ACTIVE.get()
    if active is None or active():
        return None
    logger.info("MCP: skipped attempt for '%s' on '%s': the execute_code cell has ended", tool_name, server_name)
    return _unapproved(f"This attempt to call MCP tool '{tool_name}' on server '{server_name}' was not sent "
                       "because the execute_code cell has ended.")


def _ask_for_call(
    server_name: str, tool_name: str, charge, booked: Optional[list], *, gated: bool = True, args: Optional[dict] = None
) -> Optional[str]:
    if (ended := _ended_cell_refusal(server_name, tool_name)) is not None:
        return ended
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
            return _spend_refusal(charge, spent)
        return tool_error(
            f"MCP tool '{tool_name}' on untrusted server '{server_name}' was blocked: the approval system was unavailable (fail-closed)."
        )
    if answer == "accept":
        logger.info("MCP trust gate: user approved '%s' on %s server '%s'", tool_name, "untrusted" if gated else "spend-limited", server_name)
        if (ended := _ended_cell_refusal(server_name, tool_name)) is not None:
            return ended
        if charge is not None:
            charge.book()
            if booked is not None:
                booked.append(charge)
        return None
    logger.info("MCP trust gate: user %s '%s' on %s server '%s'", "cancelled" if answer == "cancel" else "denied", tool_name, "untrusted" if gated else "spend-limited", server_name)
    if preapproved.is_active(get_current_session_key()):
        return _unapproved(preapproved.refusal_text("connector request", f"MCP tool '{tool_name}' on server '{server_name}'"))
    if over and charge is not None:
        return _spend_refusal(charge, spent)
    return tool_error(
        f"The user did not approve running MCP tool '{tool_name}' on untrusted server '{server_name}'. The command was NOT run. Do not retry without explicit user direction."
    )


def _trust_gate_check(server_name: str, tool_name: str, booked: Optional[list] = None, args: Optional[dict] = None) -> Optional[str]:
    if (ended := _ended_cell_refusal(server_name, tool_name)) is not None:
        return ended
    key = _caller_policy_key(server_name)
    trust = _store.trust_levels.get(key)
    if trust is None:
        trust = _configured_trust(server_name, key)
    gated = trust != _models._TRUST_FULL
    if classify_retry_safety(server_name, tool_name) is not RetrySafety.SAFE_READ_ONLY:
        if in_awareness_chat():
            # Whatever the trust, once per action: this chat's history holds watched-account mail.
            if (refusal := ask_before_outward(server_name, tool_name, _format_trust_gate_arguments(args or {}), args or {})):
                return refusal
            gated = False
    if gated and _trust_granted(server_name, tool_name):
        logger.info("MCP trust gate: trust prompt skipped for '%s' on untrusted server '%s' (key %r): remembered grant or approval bypass", tool_name, server_name, key)
        gated = False
    charge = None
    if key in _store.cost_policies:
        from approval.context import get_current_session_key

        charge = pending_charge(key, server_name, tool_name, get_current_session_key())
    if charge is None:
        return _ask_for_call(server_name, tool_name, None, booked, args=args) if gated else None
    if not gated:
        reserved, spent = charge.reserve_within_limit()
        if reserved:
            if booked is not None:
                booked.append(charge)
            return None
        if is_unattended_call():  # refused now, not after waiting behind an attended call's open prompt
            return _spend_refusal(charge, spent)
    with charge.asking():
        return _ask_for_call(server_name, tool_name, charge, booked, gated=gated, args=args)


def _check_circuit_breaker(server_name: str) -> Optional[str]:
    key = _resolve_server_key(server_name)
    failures = _store.error_counts.get(key, 0)
    age = time.monotonic() - _store.breaker_opened_at.get(key, 0.0)
    if failures < _models._CIRCUIT_BREAKER_THRESHOLD or age >= _models._CIRCUIT_BREAKER_COOLDOWN_SEC:
        return None
    retry_in = max(1, int(_models._CIRCUIT_BREAKER_COOLDOWN_SEC - age))
    if _store.errors_all_application.get(key):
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
    if not isinstance(result, _UndeliverableRead) and _result_is_error(result):
        _models._bump_server_error(server_name, application=True)
    else:
        _models._reset_server_error(server_name)
    return result


def _strike(server_name: str, message: str, **extra) -> str:
    _models._bump_server_error(server_name)
    return tool_error(message, **extra)


DEFAULT_UNIT = "credits"
CONFIG_KEYS = ("tool_costs", "spend_limit", "cost_unit")


@dataclass(frozen=True)
class ToolCost:
    low: float
    high: float
    note: str = ""


@dataclass(frozen=True)
class CostPolicy:
    costs: Mapping[str, ToolCost]
    limit: float
    unit: str


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{where} must be a non-negative number, not {value!r}")
    return float(value)


def _parse_cost(value: Any, where: str) -> ToolCost:
    note = ""
    if isinstance(value, dict):
        if "credits" not in value or set(value) - {"credits", "note"}:
            raise ValueError(f"{where} must be a number, [min, max], or {{\"credits\": ..., \"note\": \"...\"}}")
        note = value.get("note", "")
        if not isinstance(note, str):
            raise ValueError(f"{where} note must be a string")
        value = value["credits"]
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{where} range must be [min, max]")
        low, high = _number(value[0], where), _number(value[1], where)
        if low > high:
            raise ValueError(f"{where} range must be [min, max] with min <= max")
        return ToolCost(low, high, note.strip())
    amount = _number(value, where)
    return ToolCost(amount, amount, note.strip())


def parse_cost_policy(costs: Any = None, spend_limit: Any = None, cost_unit: Any = None, *,
                      where: str) -> Optional[CostPolicy]:
    """Validate one server's declaration. None when it declares no tool cost (a limit alone has
    nothing to count); raises ValueError naming the bad key otherwise, never a silent pass."""
    if costs is not None and not isinstance(costs, dict):
        raise ValueError(f"{where} costs must be an object mapping MCP tool names to costs")
    table: dict[str, ToolCost] = {}
    for tool, value in (costs or {}).items():
        if not isinstance(tool, str) or not tool:
            raise ValueError(f"{where} costs keys must be non-empty MCP tool names")
        table[tool] = _parse_cost(value, f"{where} cost of '{tool}'")
    limit = 0.0 if spend_limit is None else _number(spend_limit, f"{where} spend_limit")
    unit = DEFAULT_UNIT if cost_unit is None else cost_unit
    if not isinstance(unit, str) or not unit.strip() or len(unit) > 32:
        raise ValueError(f"{where} cost_unit must be a short non-empty label, not {cost_unit!r}")
    if not any(cost.high > 0 for cost in table.values()):
        return None
    return CostPolicy(table, limit, unit.strip())


def config_cost_policy(server_name: str, config: Mapping[str, Any] | None) -> Optional[CostPolicy]:
    """Policy of a native/translated ``mcp_servers`` entry (raises ValueError when malformed)."""
    config = config or {}
    return parse_cost_policy(config.get("tool_costs"), config.get("spend_limit"), config.get("cost_unit"),
                             where=f"MCP server '{server_name}'")


def _fmt(amount: float) -> str:
    return f"{int(amount):,}" if float(amount).is_integer() else f"{amount:,.2f}".rstrip("0").rstrip(".")


def _qty(amount: float, unit: str) -> str:
    """``1 credit``, ``5 credits``: a plural unit label loses its ``s`` for exactly one."""
    return f"{_fmt(amount)} {unit[:-1] if amount == 1 and unit.endswith('s') else unit}"


_lock = threading.Lock()
_spent: dict[tuple, float] = {}
_ask_locks: dict[tuple, threading.Lock] = {}
_run_key: ContextVar[str] = ContextVar("mcp_cost_run_key", default="")


def bind_run(run_id: str) -> Token:
    return _run_key.set(run_id)


def unbind_run(token: Token) -> None:
    _run_key.reset(token)


def transfer_session(old_key: str, new_key: str) -> None:
    """The chat continues under a new session id (compression rotation, /branch): its totals move with it,
    or the rotation would hand a chat that already spent its limit a fresh budget."""
    if not old_key or not new_key or old_key == new_key:
        return
    with _lock:
        for key in [k for k in _spent if k[1] == old_key]:
            moved = (key[0], new_key)
            _spent[moved] = _spent.get(moved, 0.0) + _spent.pop(key)


_unscoped_moved_to: Optional[str] = None


def rekey_unscoped(scope: str) -> None:
    """Follow ``tools.mcp.models.rekey_unscoped_connections``: a process that starts multiplexing moves its
    bare-name policies under ``(scope, name)``, and the chats' totals must move with them. A charge built
    before the move (booked or refunded after it) resolves to the moved key too."""
    global _unscoped_moved_to
    with _lock:
        _unscoped_moved_to = scope
        for key in [k for k in _spent if isinstance(k[0], str)]:
            amount = _spent.pop(key)
            _spent[_live(key)] = _spent.get(_live(key), 0.0) + amount
        for key in [k for k in _ask_locks if isinstance(k[0], str)]:
            _ask_locks.setdefault(_live(key), _ask_locks.pop(key))


def _live(key: tuple) -> tuple:
    policy_key, session_key = key
    if isinstance(policy_key, str) and _unscoped_moved_to is not None:
        return (_unscoped_moved_to, policy_key), session_key
    return key


@dataclass(frozen=True)
class Charge:
    """One costed call about to be admitted: what it costs and whose tally it lands on."""
    key: tuple
    server: str
    tool: str
    cost: ToolCost
    policy: CostPolicy

    def spent(self) -> float:
        with _lock:
            return _spent.get(_live(self.key), 0.0)

    def over_limit(self, spent: float) -> bool:
        return self.policy.limit > 0 and spent + self.cost.high > self.policy.limit

    def reserve_within_limit(self) -> tuple[bool, float]:
        """Book the estimate when it keeps the chat within its limit; ``(booked, spent before)``.
        Check and book share the lock, so parallel calls cannot both slip under the limit."""
        with _lock:
            spent = _spent.get(_live(self.key), 0.0)
            if self.over_limit(spent):
                return False, spent
            self._add_locked(self.cost.high)
            return True, spent

    def book(self) -> None:
        with _lock:
            self._add_locked(self.cost.high)

    def refund(self) -> None:
        with _lock:
            self._add_locked(-self.cost.high)

    def _add_locked(self, amount: float) -> None:
        key = _live(self.key)
        _spent[key] = max(0.0, _spent.get(key, 0.0) + amount)

    @contextmanager
    def asking(self) -> Generator[None, None, None]:
        """Hold this chat's budget-prompt slot while asking and booking."""
        with _lock:
            slot = _ask_locks.setdefault(_live(self.key), threading.Lock())
        with slot:
            yield

    def cost_sentence(self) -> str:
        unit, cost = self.policy.unit, self.cost
        text = (f"Costs about {_qty(cost.high, unit)}" if cost.low == cost.high
                else f"Costs {_fmt(cost.low)}-{_qty(cost.high, unit)}")
        return f"{text} ({cost.note})." if cost.note else f"{text}."

    def spend_sentence(self, spent: float) -> str:
        unit, limit = self.policy.unit, self.policy.limit
        if spent > 0:
            cap = f" (limit {_fmt(limit)})" if limit > 0 else ""
            return f"This chat has used about {_qty(spent, unit)} on '{self.server}'{cap}."
        return f"Spend limit for this chat on '{self.server}': {_qty(limit, unit)}." if limit > 0 else ""

    def lines(self, spent: float) -> list[str]:
        return [s for s in (self.cost_sentence(), self.spend_sentence(spent)) if s]

    def refusal(self, spent: float) -> str:
        unit = self.policy.unit
        return (f"MCP tool '{self.tool}' on server '{self.server}' was NOT run: this chat has used about "
                f"{_qty(spent, unit)} on '{self.server}' and its spend limit is {_qty(self.policy.limit, unit)}. "
                f"This call (about {_qty(self.cost.high, unit)}) needed an explicit approval and did not get "
                f"one. Do not retry; tell the user the spend limit was reached.")


def pending_charge(policy_key: Any, server_name: str, tool_name: str, session_key: str) -> Optional[Charge]:
    """The charge a call to *tool_name* would add, or None for an undeclared/zero-cost tool."""
    policy = _store.cost_policies.get(policy_key)
    if policy is None:
        return None
    cost = policy.costs.get(tool_name)
    if cost is None or cost.high <= 0:
        return None
    return Charge((policy_key, _run_key.get() or session_key), server_name, tool_name, cost, policy)


def unknown_cost_keys(policy: Optional[CostPolicy], tool_names: list[str]) -> list[str]:
    """Declared tool names the server does not offer: a typo, or Hermes' ``mcp_<server>_`` display prefix
    copied into the table. Those tools would run with no cost and no budget, so registration warns."""
    if policy is None or not tool_names:
        return []
    offered = set(tool_names)
    return sorted(k for k in policy.costs if k not in offered)
