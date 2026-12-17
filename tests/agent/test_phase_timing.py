"""Turn timings retain monotonic wall spans and omit request payloads."""

import json
import logging
from types import SimpleNamespace

from agent import phase_timing
from agent.phase_timing import Milestone, Phase, PhaseTiming


def test_distinct_hops_and_parallel_wall_time(monkeypatch, caplog):
    now = SimpleNamespace(value=10.0)
    monkeypatch.setattr(
        phase_timing, "time", SimpleNamespace(monotonic=lambda: now.value)
    )
    trace = PhaseTiming(received=10.0)

    now.value = 10.1
    trace.tool_started("fixture-search", "hermes_tool_search")
    now.value = 10.15
    trace.tool_ended("fixture-search")
    now.value = 10.2
    trace.tool_started("fixture-describe", "tool_describe")
    now.value = 10.3
    trace.tool_ended("fixture-describe")
    now.value = 10.4
    with trace.span(Phase.APPROVAL):
        now.value = 10.6
    trace.tool_started("fixture-a", "task-update")
    now.value = 10.7
    trace.tool_started("fixture-b", "task-update")
    now.value = 10.8
    trace.tool_ended("fixture-a")
    now.value = 11.1
    trace.tool_ended("fixture-b")
    trace.mark(Milestone.FIRST_STREAM_TEXT)
    now.value = 11.3
    trace.ready()
    with caplog.at_level(logging.INFO, logger=phase_timing.__name__):
        trace.log()

    line = caplog.records[-1].getMessage()
    report = json.loads(line.split(": ", 1)[1])
    assert report["first_useful_tool_ms"] == 600
    assert report["last_tool_to_final_ms"] == 200
    phases = report["phases"]
    assert phases["tool"] == {"wall_ms": 500, "intervals_ms": [[600, 800], [700, 1100]]}
    assert phases["tool_search"]["wall_ms"] == 50
    assert phases["tool_describe"]["wall_ms"] == 100
    assert phases["approval_wait"]["wall_ms"] == 200
    assert report["milestones_ms"]["first_stream_text"] == 1100
    assert "final_verified" not in report["milestones_ms"]
    assert "fixture-" not in line and "task-update" not in line


def test_only_confirmed_writes_can_produce_a_verified_final():
    trace = PhaseTiming(received=0)
    target_a, target_b = ("test", "a"), ("test", "b")
    trace.expect(target_a, {"status": "completed"})
    trace.expect(target_b, {"status": "completed"})
    trace.confirmed(target_a, {"status": "completed"})
    trace.confirmed(target_b, {"status": "notStarted"})
    trace.ready()
    assert trace.snapshot()["pending_verifications"] == 1
    assert "final_verified" not in trace.snapshot()["milestones_ms"]
