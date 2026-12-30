"""One manager's provider prefetch: the call, its timeout and admission, and why it injected what it did."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, Protocol

from agent.hook_output_spill import spill_if_oversized
from agent.memory_provider import MemoryProvider, RecallOutcome, spawn_context_thread

logger = logging.getLogger(__name__)

# A gateway can evict an agent and rebuild one for the same session while the old manager's mem-sync
# worker still has a provider call in flight. The manager counts those calls per (profile, provider,
# session) here so the rebuilt manager's prefetch waits for them before calling the provider. The count
# is shared across manager instances; other sessions and later background calls are never blocked.
class _BackgroundCallState:
    __slots__ = ("active", "condition")

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.active = 0


_BACKGROUND_CALLS: dict[tuple[tuple[str, str], str], list[Any]] = {}
_BACKGROUND_CALLS_GUARD = threading.Lock()


@contextmanager
def _background_call_state(key: tuple[str, str], session_id: str) -> Iterator[_BackgroundCallState]:
    """Reference-counted state for one key and session, removed with its last user."""
    lock_key = (key, session_id or "")
    with _BACKGROUND_CALLS_GUARD:
        entry = _BACKGROUND_CALLS.get(lock_key)
        if entry is None:
            entry = [_BackgroundCallState(), 0]
            _BACKGROUND_CALLS[lock_key] = entry
        entry[1] += 1
        state = entry[0]
    try:
        yield state
    finally:
        with _BACKGROUND_CALLS_GUARD:
            entry[1] -= 1
            if entry[1] == 0:
                _BACKGROUND_CALLS.pop(lock_key, None)


@contextmanager
def background_provider_call(key: tuple[str, str], session_id: str) -> Iterator[None]:
    """Count an in-flight sync_turn/queue_prefetch call until it returns (success or failure)."""
    with _background_call_state(key, session_id) as state:
        with state.condition:
            state.active += 1
        try:
            yield
        finally:
            with state.condition:
                state.active -= 1
                if state.active == 0:
                    state.condition.notify_all()


def wait_for_background_provider_calls(key: tuple[str, str], session_id: str) -> None:
    """Wait until no counted call for this profile, provider and session is in flight."""
    with _background_call_state(key, session_id) as state:
        with state.condition:
            while state.active:
                state.condition.wait()


class CallGate(Protocol):
    """Process-wide admission for external provider calls (``manager._StuckCallGate``)."""

    def enter(self, key: tuple[str, str], token: object, timeout: float) -> Optional[tuple[int, int, int]]: ...

    def leave(self, key: tuple[str, str], token: object, *, ok: bool) -> None: ...


@dataclass
class ProviderPrefetch:
    """Runs each provider's prefetch for one ``MemoryManager`` and keeps this turn's outcome per provider.

    The builtin provider runs inline. An external one runs on a daemon thread bounded by ``timeout`` and
    admitted by ``gate``; a stuck call keeps running there and the gate decides whether later turns call
    again. A run is recorded as FAILED before the call, so a provider that raises stays FAILED.
    """

    gate: CallGate
    timeout: float
    spill_config: Optional[dict[str, Any]] = None  # the external provider's spill snapshot (registration)
    outcomes: dict[str, RecallOutcome] = field(default_factory=dict)

    def reset(self, names: Iterable[str] = (), outcome: Optional[RecallOutcome] = None) -> None:
        """Forget the last turn; with ``outcome``, record it for every name (a turn that asked no provider)."""
        self.outcomes = dict.fromkeys(names, outcome) if outcome is not None else {}

    def run(self, provider: MemoryProvider, query: str, *, session_id: str, key: tuple[str, str]) -> str:
        """The recall ``provider`` returns for ``query`` (``""`` when nothing), with its outcome recorded."""
        self.outcomes[provider.name] = RecallOutcome.FAILED
        outcome, result = self._call(provider, query, session_id=session_id, key=key)
        self.outcomes[provider.name] = outcome
        return result

    def _call(self, provider: MemoryProvider, query: str, *, session_id: str,
              key: tuple[str, str]) -> tuple[RecallOutcome, str]:
        if provider.name == "builtin":
            result = provider.prefetch(query, session_id=session_id) or ""
            return (RecallOutcome.RECALLED if result.strip() else RecallOutcome.NO_MATCH), result

        result_box: dict[str, Any] = {}

        def _run() -> None:
            wait_for_background_provider_calls(key, session_id)
            try:
                result_box["value"] = provider.prefetch(query, session_id=session_id) or ""
            except Exception as exc:  # health: allow BLE001 -- plugin boundary: any provider error goes to the caller thread, which re-raises it
                result_box["error"] = exc
            finally:
                self.gate.leave(key, thread, ok="error" not in result_box)

        thread = spawn_context_thread(_run, name=f"memory-prefetch-{provider.name}")
        skipped = self.gate.enter(key, thread, self.timeout)
        if skipped:
            logger.debug("Memory provider '%s' prefetch skipped (%d stuck, %d in flight)",
                         provider.name, *skipped[:2])
            return RecallOutcome.SKIPPED_STUCK, ""
        try:
            thread.start()
        except RuntimeError:
            # Never started, so its finally never runs: drop the entry or it would count forever.
            self.gate.leave(key, thread, ok=False)
            raise

        thread.join(self.timeout)
        if thread.is_alive():
            logger.warning(
                "Memory provider '%s' prefetch timed out after %.1fs; the call keeps running in the "
                "background (later turns may skip it while the provider stays stuck)", provider.name,
                self.timeout,
            )
            return RecallOutcome.TIMED_OUT, ""

        if "error" in result_box:
            raise result_box["error"]
        result = result_box.get("value", "")
        if not result.strip():
            return RecallOutcome.NO_MATCH, result
        # Opt-in spill limits recall replayed with the user turn's api_content;
        # the registration snapshot leaves provider-ranked results intact by default.
        spilled = spill_if_oversized(
            result, session_id=session_id, source=f"{provider.name} memory prefetch output",
            config=self.spill_config,
        )
        return (RecallOutcome.RECALLED if spilled == result else RecallOutcome.TRUNCATED), spilled
