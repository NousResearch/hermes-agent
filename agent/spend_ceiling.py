"""Invocation-scoped estimated spend ceiling (`hermes chat -q --max-budget-usd`).

The ceiling binds one process's agent, never the profile: two CI jobs under one profile each carry
their own. It reads the agent's own metering (``session_estimated_cost_usd`` / ``session_cost_status``,
kept by agent/turn_usage.py), checks before every model call, and never changes the model to stay
under it. ``strict`` refuses, before every request, a route whose pricing is unknown (a fallback or a
model switch can move the route mid-turn) and a run whose latest response went unmetered (no usage, or
no price), instead of spending without a measurable ceiling. The loop's call gate and the transport's
per-attempt hook (agent/turn_api_call.py) both ask ``stop_before_call``.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

# Distinct one-shot exit codes (0 done, 1 failed, 130 interrupted, 75/78 Kanban provider walls).
SPEND_CEILING_EXIT_CODE = 6
UNPRICED_EXIT_CODE = 5
CEILING_EXIT_REASON = "spend_ceiling_reached"
UNPRICED_EXIT_REASON = "spend_ceiling_unpriced"
UNENFORCEABLE_EXIT_REASON = "spend_ceiling_unenforceable"


def parse_ceiling(value: str) -> float:
    """argparse ``type`` for ``--max-budget-usd``: a positive, finite dollar amount."""
    import argparse
    try:
        amount = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a dollar amount: {value!r}") from None
    if not math.isfinite(amount) or amount <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive dollar amount: {value!r}")
    return amount


@dataclass
class InvocationSpend:
    """Kept by the one-shot CLI, not by the replaceable gateway client or the resumed session."""

    spent_usd: float = 0.0
    unmetered: bool = False


def bind_client(cli: Any, client: Any) -> None:
    ceiling, strict = getattr(cli, "_spend_ceiling", (None, False))
    if ceiling is None:
        bind(client, None, False)
        return
    balance = vars(cli).setdefault("_invocation_spend", InvocationSpend())
    client._invocation_spend = balance
    bind(client, ceiling, strict, balance.spent_usd, balance.unmetered)


def bind(agent: Any, ceiling_usd: Optional[float], strict: bool, spent_usd: float = 0.0,
         unmetered: bool = False, *, unattributed: bool = False) -> None:
    """Attach this invocation's ceiling to its agent (None = no ceiling). Spend is measured from here:
    a resumed or cached agent's earlier runs never count against a new invocation's ceiling.
    ``spent_usd`` / ``unmetered`` carry what this invocation's EARLIER turns (follow-ups, steers,
    notification and goal turns) already spent, so one invocation shares one balance across turns."""
    agent.spend_ceiling_usd = ceiling_usd
    agent.spend_ceiling_strict = bool(strict and ceiling_usd is not None)
    agent.spend_ceiling_base_usd = float(getattr(agent, "session_estimated_cost_usd", 0.0) or 0.0) - float(spent_usd or 0.0)
    agent.spend_ceiling_base_calls = int(getattr(agent, "session_api_calls", 0) or 0)
    agent.spend_ceiling_prior_usd = float(spent_usd or 0.0)
    agent.spend_ceiling_prior_unmetered = bool(unmetered and ceiling_usd is not None)
    # A gateway-admitted completion whose producing run is unknown while a budgeted run is attached
    # (gateway/session_cli_turn.attached_spend_row): refused before its first call, charged to no one.
    agent.spend_ceiling_unattributed = bool(unattributed and ceiling_usd is not None)


def note_unmetered(agent: Any) -> None:
    """Spend this invocation made outside the agent's own responses (a subagent whose calls went
    unpriced) has no known amount: the total stays a lower bound and ``strict`` refuses the next call."""
    if bound_ceiling(agent) is not None:
        agent.spend_ceiling_prior_unmetered = True


def bound_ceiling(agent: Any) -> Optional[float]:
    """Only budgeted invocations bind a limit; other agents may lack the field entirely."""
    return getattr(agent, "spend_ceiling_usd", None)


def _route_has_pricing(agent: Any) -> bool:
    from agent.usage_pricing import has_known_pricing
    return has_known_pricing(getattr(agent, "model", "") or "", provider=getattr(agent, "provider", None),
                             base_url=getattr(agent, "base_url", None), api_key=getattr(agent, "api_key", None))


def _unmetered_cause(agent: Any, status: Any) -> Optional[str]:
    """Why the next request cannot be metered, else None. The route is checked before every request,
    never only the first: the route answering now may not be the one that was checked. A response
    this invocation already got must have been priced: an earlier priced one never stands in for it."""
    if getattr(agent, "spend_ceiling_unattributed", False):
        return "owner_unknown"
    if not _route_has_pricing(agent):
        return "route_unpriced"
    if getattr(agent, "spend_ceiling_prior_unmetered", False):  # an earlier turn of this invocation
        return "response_unmetered"
    responded = int(getattr(agent, "session_api_calls", 0) or 0) > int(getattr(agent, "spend_ceiling_base_calls", 0) or 0)
    return "response_unmetered" if responded and status == "unknown" else None


def tally(agent: Any, api_call_count: int) -> Optional[dict[str, Any]]:
    """The invocation's running spend report (no ``stop``) when a ceiling is bound, else None. Every
    ceilinged turn result carries it: ``estimated_usd`` is the INVOCATION's total so far (earlier turns
    included), which the submitting client sends back as the next turn's ``spent_usd``."""
    ceiling = bound_ceiling(agent)
    if ceiling is None:
        return None
    spent = float(getattr(agent, "session_estimated_cost_usd", 0.0) or 0.0) - float(
        getattr(agent, "spend_ceiling_base_usd", 0.0) or 0.0)
    status = getattr(agent, "session_cost_status", "unknown")
    if getattr(agent, "spend_ceiling_prior_unmetered", False):
        status = "unknown"  # an earlier turn's response went unmetered: the total is a lower bound
    return {"ceiling_usd": ceiling, "estimated_usd": round(spent, 6), "model_calls": api_call_count,
            "cost_status": status, "model": getattr(agent, "model", None)}


_UNMETERED_WHY = {
    "response_unmetered": "the last model response could not be metered (no usage or no price)",
    "owner_unknown": "this background result cannot be attributed to the budgeted run",
}


def stop_before_call(agent: Any, api_call_count: int) -> Optional[tuple[str, str, dict[str, Any]]]:
    """``(exit_reason, message, report)`` when the next model call must not be made, else None."""
    report = tally(agent, api_call_count)
    if report is None:
        return None
    ceiling, spent, status = report["ceiling_usd"], report["estimated_usd"], report["cost_status"]
    if getattr(agent, "spend_ceiling_strict", False) and (cause := _unmetered_cause(agent, status)):
        report["stop"], report["cause"] = "unpriced", cause
        why = _UNMETERED_WHY.get(cause) or f"no price is known for {report['model']}"
        return (UNPRICED_EXIT_REASON, f"Spend ceiling ${ceiling:.2f} requires pricing, but {why}; "
                "no further model call was made.", report)
    if spent >= ceiling:
        report["stop"] = "ceiling"
        report["overshoot_usd"] = round(spent - ceiling, 6)
        return (CEILING_EXIT_REASON, f"Spend ceiling reached: estimated ${spent:.4f} of ${ceiling:.2f} after "
                f"{api_call_count} model call(s); no further model call was made.", report)
    return None


# Runtimes that run the whole turn outside the generic loop's per-call gate (``_may_call_model``):
# the codex app-server makes its own model calls in its subprocess, so no ceiling check reaches them.
_UNGATED_API_MODES = frozenset({"codex_app_server"})


def stop_after_request(agent: Any, api_call_count: int, result: Optional[dict[str, Any]]) -> Optional[tuple[str, str, dict[str, Any]]]:
    """Check even a final reply. A concurrent provider refusal already stops the run:
    keep its clean history and durable boundary for gateway cleanup, adding only the
    receipt that determines the CLI exit code.
    """
    stop = stop_before_call(agent, api_call_count)
    if stop and result and result.get("failure_reason") == "content_policy_blocked":
        result["spend_ceiling"] = stop[2]
        return None
    return stop


def refuse_unenforceable_turn(agent: Any, history: Any) -> Optional[dict[str, Any]]:
    """For a local turn refused before send, keep prior history and skip persisting the new prompt."""
    refusal = unenforceable_refusal(agent)
    if refusal is None:
        return None
    from agent.agent_runtime_helpers import note_turn_persisted
    note_turn_persisted(agent)
    return {**refusal, "messages": list(history or [])}


def unenforceable_refusal(agent: Any) -> Optional[dict[str, Any]]:
    """The turn's result when a bound ceiling cannot be enforced on *agent*'s runtime, else None.
    Refused before anything is sent (exit 5, like an unpriced route under ``--require-pricing``),
    never run without the requested ceiling."""
    ceiling = bound_ceiling(agent)
    api_mode = getattr(agent, "api_mode", None)
    if ceiling is None or api_mode not in _UNGATED_API_MODES:
        return None
    report = {"ceiling_usd": ceiling, "estimated_usd": 0.0, "model_calls": 0, "stop": "unenforceable",
              "api_mode": api_mode, "model": getattr(agent, "model", None)}
    message = (f"Spend ceiling ${ceiling:.2f} cannot be enforced on the {api_mode} runtime (it makes its own "
               "model calls); nothing was sent. Run without --max-budget-usd, or switch "
               "model.openai_runtime back to the default for this run.")
    return {"final_response": message, "messages": [], "api_calls": 0, "completed": False, "failed": False,
            "turn_exit_reason": UNENFORCEABLE_EXIT_REASON, "spend_ceiling": report}


def exit_code_for(result: Any) -> Optional[int]:
    """The one-shot exit code for a ceiling stop, else None."""
    stop = (result or {}).get("spend_ceiling") if isinstance(result, dict) else None
    if not isinstance(stop, dict) or not stop.get("stop"):
        return None
    return UNPRICED_EXIT_CODE if stop["stop"] in ("unpriced", "unenforceable") else SPEND_CEILING_EXIT_CODE


# Background producer provenance. The gateway binds, for the turn it executes, which invocation that
# turn runs for (``producer_scope``): ``(subscription, ceiling)`` for a ``--max-budget-usd`` run still
# attached through that gateway-assigned subscription, ``(None, None)`` for known unbudgeted work. A
# background process or async delegation started inside it records that value under its own id
# (``record_producer``), and the completion, watch match or folded batch that id later wakes resolves it
# (``producer_of``). Held only in this process's memory: no row, environment or client field can name
# a producer, and an id recorded nowhere (another process, a restart) stays unknown.
_PRODUCER: ContextVar[Optional[tuple]] = ContextVar("spend_ceiling_producer", default=None)
_PRODUCED: OrderedDict[tuple[str, str], tuple] = OrderedDict()
_PRODUCED_LIMIT = 4096
_PRODUCED_LOCK = threading.Lock()


@contextmanager
def producer_scope(producer: Optional[tuple]):
    token = _PRODUCER.set(producer)
    try:
        yield
    finally:
        _PRODUCER.reset(token)


def current_producer() -> Optional[tuple]:
    return _PRODUCER.get()


def record_producer(kind: str, key: str) -> None:
    """Remember the executing turn's producer for background work *key* (``kind``: process/delegation).
    A budgeted producer, and any producer a managed worker binds (its memory ends with the turn), is
    also written to the profile's durable record, so a restart, this table's eviction or the worker
    route still resolves it."""
    producer = _PRODUCER.get()
    if producer is None or not key:
        return
    with _PRODUCED_LOCK:
        _PRODUCED[(kind, key)] = producer
        _PRODUCED.move_to_end((kind, key))
        while len(_PRODUCED) > _PRODUCED_LIMIT:
            _PRODUCED.popitem(last=False)
    from agent.runtime_session_store import is_worker_process
    if producer[0] is not None or is_worker_process():
        _durable_update(lambda data: _bounded(data["work"], f"{kind}:{key}", list(producer)))


def producer_of(kind: str, key: str, home=None) -> Optional[tuple]:
    """The producer recorded for *key* (this process first, then the durable record), None when unknown."""
    with _PRODUCED_LOCK:
        found = _PRODUCED.get((kind, key))
    if found is not None:
        return found
    stored = _durable_read(home)["work"].get(f"{kind}:{key}")
    return tuple(stored) if valid_producer(stored) else None


def valid_producer(value) -> bool:
    """*value* is a serialized producer: ``[subscription, usd]`` both set (a budgeted run) or both None."""
    return (isinstance(value, list) and len(value) == 2
            and (value[0] is None or isinstance(value[0], str))
            and (value[1] is None or type(value[1]) in (int, float))
            and (value[0] is None) == (value[1] is None))


# The durable side: ``<profile home>/spend_producers.json``, written only by the gateway and the managed
# workers it launches (never from a client field). ``work`` maps background work to its producer;
# ``sessions`` lists every session that admitted a budgeted run, so work whose producer is lost anyway
# (an unbudgeted in-process record evicted or dropped by a restart, a capped-out entry) is refused
# there rather than run unbounded. A session that never had a budgeted run is unaffected.
_DURABLE_LIMIT = 4096
_DURABLE_NAME = "spend_producers.json"


def _bounded(table: dict, key: str, value) -> None:
    table.pop(key, None)
    table[key] = value
    for stale in list(table)[:max(0, len(table) - _DURABLE_LIMIT)]:
        del table[stale]


def _durable_path(home=None):
    from pathlib import Path
    from hermes_constants import get_hermes_home
    return Path(home) / _DURABLE_NAME if home else get_hermes_home() / _DURABLE_NAME


def _durable_read(home=None) -> dict:
    import json
    try:
        data = json.loads(_durable_path(home).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {}
    return {"work": data.get("work") if isinstance(data.get("work"), dict) else {},
            "sessions": data.get("sessions") if isinstance(data.get("sessions"), dict) else {}}


def _durable_update(mutate, home=None) -> None:
    from hermes_cli.active_sessions import _FileLock
    from utils import atomic_json_write
    path = _durable_path(home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _FileLock(path.with_name(path.name + ".lock")):
            data = _durable_read(home)
            mutate(data)
            atomic_json_write(path, data)
    except OSError:
        import logging
        logging.getLogger(__name__).warning("Could not persist spend producer record", exc_info=True)


def note_budgeted_session(session_id: str, home=None) -> None:
    """Durably mark *session_id* as having admitted a ``--max-budget-usd`` run."""
    import time
    if session_id:
        _durable_update(lambda data: _bounded(data["sessions"], session_id, time.time()), home)


def had_budgeted_run(session_id: str, home=None) -> bool:
    return bool(session_id) and session_id in _durable_read(home)["sessions"]
