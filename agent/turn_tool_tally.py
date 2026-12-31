"""Thread-safe positive refusal evidence bound to the attempt's original turn, and whether a tool of
that turn may have run when one of its tool rounds could not be saved."""
from functools import wraps
import json
import threading

_lock = threading.Lock()


def reset(agent):
    with _lock:
        agent._turn_tool_tally = {"attempted": 0, "refused": 0, "refused_names": [], "not_started": 0,
                                  "unsaved_after_run": False, "issued": 0}


def _tally(agent):
    return getattr(agent, "_turn_tool_tally", None)


def _attempted_tally(agent):
    tally = _tally(agent)
    return tally if tally is not None and tally["attempted"] > 0 else None


def _may_have_run(tally) -> bool:
    # Calls with no proof they did not run (inline tools, connectors, malformed arguments) count as run.
    return tally["attempted"] > tally["refused"] + tally["not_started"]


def note_unsaved_round(agent) -> None:
    """A tool round could not be saved: record whether any call of this turn may have run (not refused,
    not stopped before its handler), so the storage explainer does not recommend a blind retry."""
    with _lock:
        tally = _tally(agent)
        if tally is not None:
            tally["unsaved_after_run"] = _may_have_run(tally)


def unsaved_after_run(agent) -> bool:
    with _lock:
        tally = _tally(agent)
        return tally is not None and tally["unsaved_after_run"]


def count_issued(agent, row) -> None:
    """Book the tool calls of one assistant row the turn staged into history (a model tool round, a
    scripted prelude step, a projected Codex row), counted when issued so later history rewrites
    (mid-turn user notes, compaction) cannot lose them."""
    calls = row.get("tool_calls") if isinstance(row, dict) else None
    if not isinstance(calls, list) or not calls:
        return
    with _lock:
        tally = _tally(agent)
        if tally is not None:
            tally["issued"] += len(calls)


def issued(agent) -> int:
    """Tool calls issued this turn (0 outside a turn)."""
    with _lock:
        tally = _tally(agent)
        return tally.get("issued", 0) if tally is not None else 0


def count_not_started(tally) -> None:
    """Book one registry call stopped before its handler on ``tally`` (a turn's tally; None outside a turn)."""
    if tally is not None:
        with _lock:
            tally["not_started"] += 1


def export(agent, result):
    with _lock:
        tally = _attempted_tally(agent)
        if isinstance(result, dict) and tally is not None:
            result.update(tool_calls_attempted=tally["attempted"], tool_calls_refused=tally["refused"],
                          tool_calls_refused_names=list(tally["refused_names"]))
            # Preserve an explicit persistence-failure verdict (unsaved_after_run) when already stamped.
            result.setdefault("tools_may_have_run", _may_have_run(tally))


def _guard_refused(name, result):
    if name != "terminal" or not isinstance(result, str) or len(result) >= 65536 or not result.lstrip().startswith("{"):
        return False
    try:
        body = json.loads(result)
    except ValueError:
        return False
    # exit_code -1: the approval / workdir envelope; 1: the terminal guards' ``_blocked_json``.
    return (isinstance(body, dict) and body.get("output") == "" and body.get("exit_code") in (-1, 1)
            and "error" in body and (body.get("status") in ("blocked", "pending_approval")
                                     or body.get("approval_pending") is True))


def count_attempt(agent):
    """Book one attempt that is not a refusal; returns the turn's tally (None outside a turn).
    A call whose arguments never parsed is answered before execution middleware runs, and it
    counts here: else one malformed call beside one refused call read as every call refused."""
    with _lock:
        tally = _tally(agent)
        if tally is not None:
            tally["attempted"] += 1
        return tally


def track_attempt(run):
    """Exceptions, unfinished calls and middleware short-circuits are attempts, never positive
    refusals: execution middleware may replace a call with a real result (cache, Relay handoff)."""
    @wraps(run)
    def tracked(agent, **kwargs):
        tally = count_attempt(agent)
        state = run(agent, **kwargs)
        if tally is not None and (state.blocked or _guard_refused(kwargs["function_name"], state.result)):
            with _lock:
                tally["refused"] += 1
                name = kwargs["function_name"]
                if name not in tally["refused_names"] and len(tally["refused_names"]) < 5:
                    tally["refused_names"].append(name)
        return state
    return tracked
