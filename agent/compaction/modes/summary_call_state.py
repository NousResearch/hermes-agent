"""``SummaryCallState``: the compressor state one summary call leaves behind besides the summary.

The main-model fallback after a failed summary model, and the warning it raises (the next compaction tries the
summary model again, inline or prepared alike). A prepared pass records it on its worker copy and a splice adopts
it onto the live compressor, so a spliced summary leaves the same state an inline one would.

``summary_failure_class`` names a failed call's outcome the way an inline attempt logs it.

Imported at call time by ``agent.compaction.modes.prepared`` (a module that imports nothing first-party at load),
and itself stdlib-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["SummaryCallState", "apply_call_state", "summary_failure_class"]

# The compressor attribute behind each field, in field order: the keys of the dictionary a pass recorded before
# this record existed, which a process updated in place may still hand over (see ``apply_call_state``).
_ATTRIBUTES = ("summary_model", "_last_aux_model_failure_error", "_last_aux_model_failure_model",
               "_last_aux_resolved_model")


@dataclass(frozen=True)
class SummaryCallState:
    summary_model: Any
    aux_model_failure_error: Any
    aux_model_failure_model: Any
    aux_resolved_model: Any

    @classmethod
    def of(cls, compressor: Any) -> SummaryCallState:
        """The state on ``compressor`` (a ``ContextCompressor``, which sets every field in ``__init__``)."""
        return cls(compressor.summary_model, compressor._last_aux_model_failure_error,
                   compressor._last_aux_model_failure_model, compressor._last_aux_resolved_model)

    def apply_to(self, compressor: Any) -> None:
        """Carry this state onto ``compressor``."""
        compressor.summary_model = self.summary_model
        compressor._last_aux_model_failure_error = self.aux_model_failure_error
        compressor._last_aux_model_failure_model = self.aux_model_failure_model
        compressor._last_aux_resolved_model = self.aux_resolved_model

    def items(self) -> tuple[tuple[str, Any], ...]:
        """``(compressor attribute, value)`` pairs: the dictionary view a pre-update ``adopt()`` iterates (it sets
        each named attribute), so a summary this record rides on still splices in a process updated in place."""
        return tuple(zip(_ATTRIBUTES, (self.summary_model, self.aux_model_failure_error,
                                       self.aux_model_failure_model, self.aux_resolved_model)))


def apply_call_state(compressor: Any, call_state: Any) -> None:
    """Carry a pass's call state onto ``compressor``. A ``PreparedCompaction`` class kept from before an in-place
    update (``prepared._prior_owned``) still runs its own pass, which records a dictionary keyed by compressor
    attribute: it is read as this record, a missing key keeping the compressor's value. None carries nothing."""
    if isinstance(call_state, dict):
        current = SummaryCallState.of(compressor)
        call_state = SummaryCallState(*(call_state.get(name, value) for name, value in current.items()))
    if isinstance(call_state, SummaryCallState):
        call_state.apply_to(compressor)


def summary_failure_class(worker: Any) -> str:
    """The class an inline attempt logs for this failed summary call: a terminal failure first."""
    from agent.compaction.context_compressor import _TERMINAL_SUMMARY_FAILURES

    terminal = next((cls for flag, cls, _ in _TERMINAL_SUMMARY_FAILURES if getattr(worker, flag, False)), None)
    return terminal or (worker._active_compression_telemetry or {}).get("failure_class") or "summary_generation_failed"
