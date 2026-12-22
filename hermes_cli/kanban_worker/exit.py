"""Typed dead-worker dispositions shared by the Kanban dispatcher paths."""

from dataclasses import dataclass
from typing import Optional

# Public worker/dispatcher protocol; kanban_db keeps these names available to callers.
KANBAN_RATE_LIMIT_EXIT_CODE = 75  # EX_TEMPFAIL: a transient provider wall, not a task failure.
KANBAN_POLICY_REFUSAL_EXIT_CODE = 77  # EX_NOPERM: request content/data policy, not the credential.
KANBAN_TERMINAL_PROVIDER_EXIT_CODE = 78  # EX_CONFIG: rejected credentials/model/TLS configuration.


def exit_code_kind(code: int) -> tuple[str, int]:
    """``(kind, code)`` for a worker's exit code, however it was observed."""
    kinds = {0: "clean_exit", KANBAN_RATE_LIMIT_EXIT_CODE: "rate_limited",
             KANBAN_TERMINAL_PROVIDER_EXIT_CODE: "terminal_provider",
             KANBAN_POLICY_REFUSAL_EXIT_CODE: "policy_refused"}
    return kinds.get(code, "nonzero_exit"), code


@dataclass
class DeadWorker:
    """How the dispatcher should book one dead worker."""

    kind: str
    code: Optional[int]
    error_text: str
    event_kind: str
    event_payload: dict
    protocol_violation: bool = False
    rate_limited: bool = False
    terminal_provider: bool = False
    """Terminal provider configuration errors trip the breaker on the first occurrence."""

    @property
    def run_outcome(self) -> str:
        if self.kind == "policy_refused":
            return "policy_refused"
        return "rate_limited" if self.rate_limited else "crashed"
