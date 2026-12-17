"""Local, payload-free phase timings for the existing gateway turn trace."""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager
from enum import Enum
from uuid import uuid4

logger = logging.getLogger(__name__)


class Phase(str, Enum):
    TRANSCRIPTION = "transcription"
    SEARCH = "tool_search"
    SCHEMA = "tool_describe"
    INVENTORY = "schema_assembly"
    MODEL = "model_request"
    TOOL = "tool"
    APPROVAL = "approval_wait"
    APPLY = "provider_write"
    VERIFY = "targeted_verification"


class Milestone(str, Enum):
    FIRST_STREAM_TEXT = "first_stream_text"
    FIRST_TEXT_DELIVERED = "first_text_delivered"
    FIRST_VOICE_SUBMITTED = "first_voice_submitted"
    FINAL_READY = "final_ready"
    FINAL_VERIFIED = "final_verified"
    FINAL_TEXT_DELIVERED = "final_text_delivered"


def _wall_time(intervals: list[tuple[float, float]]) -> float:
    total, last = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, last))
        last = max(end, last)
    return total


class PhaseTiming:
    def __init__(self, received: float) -> None:
        self.received = received
        self._id = uuid4().hex[:12]
        self._lock = threading.Lock()
        self._spans: dict[Phase, list[tuple[float, float]]] = {}
        self._marks: dict[Milestone, float] = {}
        self._tools: dict[str, tuple[Phase, float]] = {}
        self._checks: dict[tuple, dict] = {}
        self._ready = False
        self._verification_failed = False
        self._verified = 0

    def mark(self, milestone: Milestone) -> None:
        with self._lock:
            self._marks.setdefault(milestone, time.monotonic())

    def record(self, phase: Phase, start: float) -> None:
        end = time.monotonic()
        with self._lock:
            spans = self._spans.setdefault(phase, [])
            if len(spans) < 64:
                spans.append((start, end))

    @contextmanager
    def span(self, phase: Phase):
        start = time.monotonic()
        try:
            yield
        finally:
            self.record(phase, start)

    def tool_started(self, call_id: str | None, name: str) -> None:
        if not call_id:
            return
        phases = {
            "tool_search": Phase.SEARCH,
            "hermes_tool_search": Phase.SEARCH,
            "tool_describe": Phase.SCHEMA,
        }
        with self._lock:
            if len(self._tools) < 64:
                self._tools[call_id] = (phases.get(name, Phase.TOOL), time.monotonic())

    def tool_ended(self, call_id: str | None) -> None:
        if call_id is None:
            return
        with self._lock:
            started = self._tools.pop(call_id, None)
        if started is not None:
            self.record(*started)

    def expect(self, target: tuple, patch: dict) -> None:
        with self._lock:
            if len(self._checks) < 64 or target in self._checks:
                self._checks.setdefault(target, {}).update(patch)
            else:
                self._verification_failed = True

    def expected(self, target: tuple) -> dict | None:
        with self._lock:
            value = self._checks.get(target)
            return dict(value) if value else None

    def confirmed(self, target: tuple, expected: dict) -> None:
        with self._lock:
            if self._checks.get(target) != expected:
                return
            self._checks.pop(target)
            self._verified += 1

    def failed_verification(self) -> None:
        with self._lock:
            self._verification_failed = True

    def ready(self, *, completed: bool = True) -> None:
        with self._lock:
            self._ready = True
            now = time.monotonic()
            self._marks.setdefault(Milestone.FINAL_READY, now)
            if (
                completed
                and self._verified
                and not self._checks
                and not self._verification_failed
            ):
                self._marks.setdefault(Milestone.FINAL_VERIFIED, now)

    def _ms(self, timestamp: float) -> int:
        return round(max(0.0, timestamp - self.received) * 1000)

    def snapshot(self) -> dict:
        with self._lock:
            phases = {
                phase.value: {
                    "wall_ms": round(_wall_time(spans) * 1000),
                    "intervals_ms": [
                        [self._ms(start), self._ms(end)] for start, end in sorted(spans)
                    ],
                }
                for phase, spans in self._spans.items()
            }
            useful = self._spans.get(Phase.TOOL, [])
            final = self._marks.get(Milestone.FINAL_READY)
            result = {
                "trace": self._id,
                "received_ms": 0,
                "phases": phases,
                "milestones_ms": {
                    name.value: self._ms(at) for name, at in self._marks.items()
                },
                "verified_writes": self._verified,
                "pending_verifications": len(self._checks),
            }
            if useful:
                result["first_useful_tool_ms"] = self._ms(
                    min(start for start, _ in useful)
                )
                if final is not None:
                    result["last_tool_to_final_ms"] = round(
                        max(0.0, final - max(end for _, end in useful)) * 1000
                    )
            return result

    def log(self) -> None:
        logger.info(
            "Turn phase timing: %s", json.dumps(self.snapshot(), separators=(",", ":"))
        )

    def final_delivered(self) -> None:
        self.mark(Milestone.FIRST_TEXT_DELIVERED)
        self.mark(Milestone.FINAL_TEXT_DELIVERED)
        if self._ready:
            logger.info(
                "Turn phase delivery: %s",
                json.dumps(
                    {
                        "trace": self._id,
                        "first_text_delivered_ms": self._ms(
                            self._marks[Milestone.FIRST_TEXT_DELIVERED]
                        ),
                        "final_text_delivered_ms": self._ms(
                            self._marks[Milestone.FINAL_TEXT_DELIVERED]
                        ),
                    },
                    separators=(",", ":"),
                ),
            )
