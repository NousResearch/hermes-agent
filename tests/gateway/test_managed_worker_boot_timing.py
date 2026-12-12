"""The worker names its own boot cost (t_38098310).

A one-turn worker spent ~8 s booting before it could answer, and nothing in any log said
where the seconds went, so every latency claim about the boot path had to be argued from
local probes. ``boot_leg``/``boot_report`` are the worker's own measurement: one INFO line
into the profile's managed-worker.log, anchored on process birth so the interpreter start
and dependency selection are counted (that is the wall a user waits on after pressing send).

These tests pin the contract of that line — and that a timed step still raises.
"""
import logging

import pytest

from agent import managed_worker as mw


@pytest.fixture(autouse=True)
def _clean_legs():
    saved = dict(mw._BOOT_LEGS)
    mw._BOOT_LEGS.clear()
    yield
    mw._BOOT_LEGS.clear()
    mw._BOOT_LEGS.update(saved)


def _boot_lines(caplog):
    return [r.getMessage() for r in caplog.records if "worker boot" in r.getMessage()]


def test_a_leg_records_its_own_duration():
    with mw.boot_leg("mcp"):
        sum(range(200_000))  # measurable work; a leg must record the wall it wrapped
    assert mw._BOOT_LEGS["mcp"] > 0


def test_a_timed_step_still_raises_and_still_reports():
    """Timing must never swallow the step's failure: the worker's death reason matters."""
    with pytest.raises(RuntimeError):
        with mw.boot_leg("runtime"):
            raise RuntimeError("boom")
    assert "runtime" in mw._BOOT_LEGS


def test_boot_report_names_the_wait_and_every_leg(caplog):
    with mw.boot_leg("mcp"):
        pass
    with mw.boot_leg("runtime"):
        pass
    with caplog.at_level(logging.INFO, logger="agent.managed_worker"):
        mw.boot_report()
    lines = _boot_lines(caplog)
    assert len(lines) == 1
    line = lines[0]
    # spawn->ready is the headline; `other` is what the legs do not explain; both legs appear.
    assert "spawn->ready" in line and "other=" in line
    assert "mcp=" in line and "runtime=" in line
    assert float(line.split("spawn->ready")[1].split("s")[0]) > 0


def test_boot_report_never_breaks_a_turn_when_identity_is_unavailable(caplog, monkeypatch):
    """A missing process identity is not a reason to fail the turn it was measuring."""
    import hermes_cli.process_identity as identity
    monkeypatch.setattr(identity, "worker_birth", lambda proc: (_ for _ in ()).throw(OSError("gone")))
    with caplog.at_level(logging.INFO, logger="agent.managed_worker"):
        mw.boot_report()
    assert _boot_lines(caplog) == []
