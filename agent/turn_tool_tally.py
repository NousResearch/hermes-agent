"""Thread-safe positive refusal evidence bound to the attempt's original turn."""
from functools import wraps
import json
import threading

_lock = threading.Lock()


def reset(agent):
    with _lock:
        agent._turn_tool_tally = {"attempted": 0, "refused": 0, "refused_names": []}


def export(agent, result):
    with _lock:
        tally = getattr(agent, "_turn_tool_tally", None)
        if isinstance(result, dict) and tally is not None and tally["attempted"] > 0:
            result.update(tool_calls_attempted=tally["attempted"], tool_calls_refused=tally["refused"],
                          tool_calls_refused_names=list(tally["refused_names"]))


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
        tally = getattr(agent, "_turn_tool_tally", None)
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
