"""Declared per-tool MCP costs and the per-chat spend tally behind the budget gate.

A server may declare what its tools spend (``tool_costs`` in config.yaml, ``costs`` in a portable
package) and a ``spend_limit`` per chat. The approval prompt then names the cost and the chat's
running total, and a call that would take the chat past the limit needs an explicit yes even on a
``trust: full`` server. Figures are the server's own declared estimates: Hermes counts the declared
figure (the top of a range) for every call it dispatched, never a vendor's bill.

Undeclared and zero-cost tools never reach any of this, so a server without a table behaves
exactly as before.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional

logger = logging.getLogger("tools.mcp_tool")

DEFAULT_UNIT = "credits"
# Native ``mcp_servers.<name>`` keys; a portable package's ``costs`` maps to ``tool_costs``.
CONFIG_KEYS = ("tool_costs", "spend_limit", "cost_unit")


@dataclass(frozen=True)
class ToolCost:
    low: float
    high: float
    note: str = ""


@dataclass(frozen=True)
class CostPolicy:
    costs: Mapping[str, ToolCost]
    limit: float  # 0 = no limit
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


# Spend per (policy key, approval session key): the policy key carries the profile scope under a
# multiplexer and the session key is the chat the approval system already isolates. The dict is the
# hot copy; every write also goes through to ``<hermes_home>/mcp-spend.db`` (ADR-003 F6), so a
# restart does not hand a chat that already spent its limit a fresh budget. Never evicted.
_lock = threading.Lock()
_spent: dict[tuple, float] = {}
# One budget prompt at a time per tally: a parallel call must see the total the previous approval booked,
# and identical prompts would otherwise coalesce into one answer that releases several charges.
_ask_locks: dict[tuple, threading.Lock] = {}
# A cron run has no chat: its approval session key is "" for every job, so the scheduler binds the run's own
# id here and each run gets its own tally instead of every job in the process sharing one.
_run_key: ContextVar[str] = ContextVar("mcp_cost_run_key", default="")

# ── Persistent spend tallies (ADR-003 F6) ────────────────────────────────────────────────────────
SPEND_DB_NAME = "mcp-spend.db"
SPEND_RETENTION_DAYS = 30
_spend_db_lock = threading.Lock()
_spend_db: Any = None            # sqlite3.Connection | False (unavailable) | None (not opened yet)
_spend_db_at: Optional[str] = None  # path the cached connection points at
_spend_db_warned = False


def spend_db_path() -> str:
    """``<hermes_home>/mcp-spend.db`` — beside the other sidecar SQLite files."""
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), SPEND_DB_NAME)


def _key_text(policy_key: Any) -> str:
    return json.dumps(list(policy_key) if isinstance(policy_key, tuple) else policy_key)


def _session_text(session_key: Any) -> str:
    return "" if session_key is None else str(session_key)


def _spend_connection():
    """The open sidecar connection, or None when persistence is unavailable (logged once).

    Callers hold ``_spend_db_lock`` for as long as they use the connection: there is ONE sqlite
    connection per process (``check_same_thread=False``), so every statement — not just the first
    open — is serialized by that lock. It is a plain ``Lock``, never re-taken from inside itself.
    """
    with _spend_db_lock:
        return _spend_connection_locked()


def _spend_connection_locked():
    """``_spend_connection`` body; the caller already holds ``_spend_db_lock``."""
    global _spend_db, _spend_db_at, _spend_db_warned
    path = spend_db_path()
    if _spend_db is not None and _spend_db is not False and _spend_db_at == path:
        return _spend_db
    if _spend_db is False and _spend_db_at == path:
        return None
    if _spend_db is not None and _spend_db is not False:
        try:
            _spend_db.close()
        except Exception:
            pass
        _spend_db = None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        conn = sqlite3.connect(path, timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("CREATE TABLE IF NOT EXISTS mcp_spend ("
                     "policy_key TEXT NOT NULL, session_key TEXT NOT NULL, amount REAL NOT NULL, "
                     "updated_at REAL NOT NULL, PRIMARY KEY (policy_key, session_key))")
        conn.execute("DELETE FROM mcp_spend WHERE updated_at < ?",
                     (time.time() - SPEND_RETENTION_DAYS * 86400,))
        conn.commit()
        _spend_db, _spend_db_at = conn, path
    except Exception as exc:
        _spend_db, _spend_db_at = False, path
        if not _spend_db_warned:
            _spend_db_warned = True
            logger.warning("MCP spend tallies cannot be persisted to %s (%s); budgets stay per-process "
                           "and are forgotten on restart", path, exc)
        return None
    return _spend_db


def _load_spend(key: tuple) -> Optional[float]:
    """The persisted tally for *key*, or None. Serialized by ``_spend_db_lock``."""
    with _spend_db_lock:
        conn = _spend_connection_locked()
        if conn is None:
            return None
        try:
            row = conn.execute("SELECT amount FROM mcp_spend WHERE policy_key=? AND session_key=?",
                               (_key_text(key[0]), _session_text(key[1]))).fetchone()
        except Exception:
            return None
    return float(row[0]) if row else None


def _write_spend(key: tuple, amount: float) -> None:
    with _spend_db_lock:
        conn = _spend_connection_locked()
        if conn is None:
            return
        try:
            conn.execute("INSERT INTO mcp_spend (policy_key, session_key, amount, updated_at) VALUES (?, ?, ?, ?) "
                         "ON CONFLICT(policy_key, session_key) DO UPDATE SET amount=excluded.amount, "
                         "updated_at=excluded.updated_at",
                         (_key_text(key[0]), _session_text(key[1]), float(amount), time.time()))
            conn.commit()
        except Exception:
            logger.debug("MCP spend write-through failed for %r", key, exc_info=True)


def _move_spend_rows(old_session: str, new_session: str, *, policy_key: Optional[str] = None) -> None:
    """Move persisted rows to a new session (or under a new policy key), summing like the dict merge."""
    with _spend_db_lock:
        conn = _spend_connection_locked()
        if conn is None:
            return
        try:
            if policy_key is None:
                rows = conn.execute("SELECT policy_key, amount FROM mcp_spend WHERE session_key=?",
                                    (_session_text(old_session),)).fetchall()
                for key_text, amount in rows:
                    _merge_row(conn, key_text, new_session, amount)
                conn.execute("DELETE FROM mcp_spend WHERE session_key=?", (_session_text(old_session),))
            else:
                rows = conn.execute("SELECT session_key, amount FROM mcp_spend WHERE policy_key=?",
                                    (_key_text(old_session),)).fetchall()
                for session_key, amount in rows:
                    _merge_row(conn, policy_key, session_key, amount)
                conn.execute("DELETE FROM mcp_spend WHERE policy_key=?", (_key_text(old_session),))
            conn.commit()
        except Exception:
            logger.debug("MCP spend row move failed (%r -> %r)", old_session, new_session, exc_info=True)


def _merge_row(conn, key_text: str, session_key: str, amount: float) -> None:
    conn.execute("INSERT INTO mcp_spend (policy_key, session_key, amount, updated_at) VALUES (?, ?, ?, ?) "
                 "ON CONFLICT(policy_key, session_key) DO UPDATE SET amount=mcp_spend.amount + excluded.amount, "
                 "updated_at=excluded.updated_at",
                 (key_text, _session_text(session_key), float(amount), time.time()))


def _reset_spend_cache() -> None:
    """Drop the in-memory tallies and the cached connection (a restart, in tests)."""
    global _spend_db, _spend_db_at
    with _lock:
        _spent.clear()
    with _spend_db_lock:
        if _spend_db not in (None, False):
            try:
                _spend_db.close()
            except Exception:
                pass
        _spend_db, _spend_db_at = None, None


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
    _move_spend_rows(old_key, new_key)


_unscoped_moved_to: Optional[str] = None  # set once the process starts multiplexing


def rekey_unscoped(scope: str) -> None:
    """Follow ``mcp_tool_scope.rekey_unscoped_connections``: a process that starts multiplexing moves its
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
    # Rows keyed by the old bare name now live under (scope, name).
    with _spend_db_lock:
        conn = _spend_connection_locked()
        if conn is not None:
            try:
                rows = conn.execute("SELECT policy_key, session_key, amount FROM mcp_spend").fetchall()
                for key_text, session_key, amount in rows:
                    try:
                        parsed = json.loads(key_text)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(parsed, str) and parsed:
                        _merge_row(conn, json.dumps([scope, parsed]), session_key, amount)
                        conn.execute("DELETE FROM mcp_spend WHERE policy_key=? AND session_key=?",
                                     (key_text, session_key))
                conn.commit()
            except Exception:
                logger.debug("MCP spend policy rekey failed", exc_info=True)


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
            key = _live(self.key)
            if key in _spent:
                return _spent[key]
        persisted = _load_spend(key)  # ADR-003 F6: a restart resumes the chat's tally
        if persisted is None:
            return 0.0
        with _lock:
            return _spent.setdefault(key, persisted)

    def over_limit(self, spent: float) -> bool:
        return self.policy.limit > 0 and spent + self.cost.high > self.policy.limit

    def reserve_within_limit(self) -> tuple[bool, float]:
        """Book the estimate when it keeps the chat within its limit; ``(booked, spent before)``.
        Check and book share the lock, so parallel calls cannot both slip under the limit."""
        with _lock:
            key = _live(self.key)
            if key not in _spent:  # resume a persisted tally (F6) before judging the limit
                persisted = _load_spend(key)
                if persisted is not None:
                    _spent[key] = persisted
            spent = _spent.get(key, 0.0)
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
        # Resume a persisted tally first, so a charge booked after a restart adds to it, not to zero.
        if key not in _spent:
            persisted = _load_spend(key)
            if persisted is not None:
                _spent[key] = persisted
        _spent[key] = max(0.0, _spent.get(key, 0.0) + amount)
        _write_spend(key, _spent[key])

    @contextmanager
    def asking(self) -> Iterator[None]:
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
    from tools.mcp_tool_common import _core
    policy = _core._server_cost_policies.get(policy_key)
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
