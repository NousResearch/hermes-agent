"""Identity and bounded result projection for work owned by an admission."""

from dataclasses import dataclass

MAX_OWNED_COMPLETIONS = 128
RESULT_BYTES = 8192
OWNED_TASK_FIELD = "_completion_owned"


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
