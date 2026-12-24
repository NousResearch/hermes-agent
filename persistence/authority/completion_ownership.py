"""Identity, bounded result projection, and public child activity for admission-owned work."""

from dataclasses import dataclass

MAX_OWNED_COMPLETIONS = 128
MAX_ROOM_CHILDREN = 128
RESULT_BYTES = 8192
OWNED_TASK_FIELD = "_completion_owned"
PUBLIC_STATES = frozenset({"queued", "running", "completed", "failed", "cancelled", "unknown"})
_TERMINAL_STATES = {
    "completed": "completed", "error": "failed", "failed": "failed", "stalled": "failed",
    "interrupted": "cancelled", "cancelled": "cancelled", "canceled": "cancelled",
}


@dataclass(frozen=True)
class AdmissionCompletion:
    session_id: str
    admission_id: str
    generation: int


def task_with_owner(task, owner):
    if owner is None:
        return task
    # The routing decision outlives removal of the original admission and its receipt.
    return (task if isinstance(task, dict) else {}) | {OWNED_TASK_FIELD: True}


def bounded_result(text: str, budget: int = RESULT_BYTES) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    return raw[:max(0, budget - 3)].decode("utf-8", errors="ignore") + "..."


def completion_summary(event) -> str:
    """Project an already redacted event without its routing, prompts or transcripts."""
    entries = event.get("results") or [event]
    lines = []
    remaining = RESULT_BYTES
    for entry in entries:
        if isinstance(entry, dict):
            value = entry.get("summary") or entry.get("error") or entry.get("status") or ""
            if isinstance(value, str) and value and remaining > 3:
                line = bounded_result(value, remaining)
                lines.append(line)
                remaining -= len(line.encode("utf-8")) + 1
    state = str(event.get("status") or "unknown")
    return bounded_result(state + ("\n" + "\n".join(lines) if lines else ""))


def indexes(task):
    if not isinstance(task, dict) or not task.get("is_batch"):
        return (0,)
    raw = task.get("task_indexes")
    if raw is None:
        raw = range(min(len(task.get("goals") or ()), MAX_ROOM_CHILDREN))
    return sorted({i for i in raw if type(i) is int and i >= 0})[:MAX_ROOM_CHILDREN]


def terminal_status(value):
    return _TERMINAL_STATES.get(value, "unknown") if isinstance(value, str) else "unknown"


def finish_rows(states, result, overall):
    """A missing child result in a partially successful batch has an unknown outcome."""
    entries = result.get("results") if isinstance(result, dict) else None
    by_index = {e["task_index"]: terminal_status(e.get("status"))
                for e in entries or () if isinstance(e, dict) and type(e.get("task_index")) is int}
    fallback = "unknown" if isinstance(entries, list) and overall == "completed" else terminal_status(overall)
    return [(idx, by_index.get(idx, fallback)) for idx in states]
