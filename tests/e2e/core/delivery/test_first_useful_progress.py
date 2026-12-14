"""First useful progress on a messaging platform, through the REAL gateway.

A deterministic tool-first replay (terminal ``sleep`` then a streamed answer) is timed from the
inbound message to: the first acknowledgement, the first VISIBLE evidence of this turn's work, the
model finishing, and the final answer becoming visible. See ``_progress_timeline`` for the rules.

Contracts:

* a typing indicator or a generic heartbeat is acknowledgement, never evidence, even when it is the
  only thing visible for seconds;
* a final send the platform stalls is reported as delivery stall, apart from generation time.
"""

from __future__ import annotations

import sys

import pytest

from tests.e2e.core.delivery._progress_timeline import ProgressTimeline, run_fixtures

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process-group gateway harness")


@pytest.fixture(scope="module")
def report(tmp_path_factory) -> dict[str, ProgressTimeline]:
    return {t.fixture: t for t in run_fixtures(tmp_path_factory.mktemp("progress-gw"))}


@pytest.mark.parametrize("fixture", ["cold", "warm", "reconnect"])
def test_tool_progress_is_evidence_and_typing_is_only_acknowledgement(report, fixture):
    t = report[fixture]
    assert t.ack_kind == "typing", t
    assert t.ack_ms is not None and t.evidence_ms is not None and t.generation_ms is not None, t
    # The tool line naming the scripted command is the first evidence: it lands while the tool runs,
    # after the typing indicator and before the model has written the answer.
    assert t.ack_ms < t.evidence_ms < t.generation_ms <= (t.final_ms or 0), t
    assert t.delivery_stall_ms is not None and t.delivery_stall_ms < 1500, t


def test_heartbeat_boilerplate_never_counts_as_evidence_and_a_stalled_send_is_not_generation(report):
    beat = report["boilerplate-heartbeat"]
    # Tool progress is off here, so the only early message is the generic heartbeat.
    assert beat.boilerplate_before_evidence >= 1, beat
    assert beat.ack_ms is not None and beat.evidence_ms is not None and beat.ack_ms < beat.evidence_ms, beat
    assert beat.evidence_ms == beat.final_ms, beat

    stalled = report["stalled-final-send"]
    assert stalled.generation_ms is not None and stalled.final_ms is not None, stalled
    assert stalled.delivery_stall_ms is not None and stalled.delivery_stall_ms >= 2000, stalled
    assert stalled.generation_ms <= stalled.final_ms - 2000, stalled
