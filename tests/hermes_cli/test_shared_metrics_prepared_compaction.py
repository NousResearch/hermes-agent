"""Opt-in shared metrics for prepared compaction (``compression.prepare_ahead``).

* Adoption: the daily snapshot says whether the profile turned the feature on, read as the agent reads it,
  and snapshots counted before the field existed still package against the v4 schema.
* ``hermes.prepared_compaction.count``: every pass and splice outcome lands as one closed-enum row in the
  profile that owns the compressor, including the rows the background pass thread records, and every
  waste mode (a summary nothing uses, a wait that timed out, a failed pass, a spliced compaction that did
  not commit) says why.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from agent.compaction.modes import prepared as pc
from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_cli.observability.shared_metrics_snapshot import collect_install_snapshot
from tests.agent.test_prepared_compaction import _agent, _compressor, _grow, _messages

SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "hermes_cli" / "observability" / "schemas"
    / "hermes.shared_metrics.v4.schema.json"
)
RESOURCE = {"architecture": "x86_64", "hermes_version": "test", "install_method": "git", "os_family": "linux"}


def test_snapshot_reports_prepare_ahead_and_older_snapshots_still_package(tmp_path, monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    states = {
        value: collect_install_snapshot({"compression": {"prepare_ahead": value}})["compression_prepare_ahead"]
        for value in (True, "yes", "on", False, "false", None)
    }
    assert states == {True: "on", "yes": "on", "on": "on", False: "off", "false": "off", None: "on"}
    current = collect_install_snapshot({})
    assert current["compression_prepare_ahead"] == "on", "absent reads on, as the agent's default"

    store = SharedMetricsStore(tmp_path / "metrics.sqlite3", tmp_path / "outbox")
    # A pre-upgrade row also predates the later group chat counts, hosting and feature tests.
    before_upgrade = {
        k: v for k, v in current.items()
        if k not in {"compression_prepare_ahead", "hosting"} and not k.startswith(("group_chat_", "experiment_"))
    }
    store.record_counter(contract.INSTALL_SNAPSHOT_METRIC, before_upgrade, RESOURCE)
    store.record_counter(contract.INSTALL_SNAPSHOT_METRIC, {**current, "compression_prepare_ahead": "on"}, RESOURCE)
    [package_path] = store.create_and_export_package()
    package = json.loads(package_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(package)
    snapshots = [m["dimensions"] for m in package["metrics"] if m["name"] == contract.INSTALL_SNAPSHOT_METRIC]
    assert sorted(d.get("compression_prepare_ahead", "absent") for d in snapshots) == ["absent", "on"]


@pytest.fixture
def marks(monkeypatch):
    """Rows as the real producer emits them, with the profile and thread each was recorded under."""
    from hermes_cli.observability import relay_shared_metrics
    from hermes_constants import get_hermes_home

    rows = []
    lock = threading.Lock()

    def record(mark, data):
        with lock:
            rows.append((mark, dict(data), str(get_hermes_home()), threading.current_thread().name))

    monkeypatch.setattr(relay_shared_metrics, "enabled", lambda: True)
    monkeypatch.setattr(relay_shared_metrics, "record_process_mark", record)
    return rows


def _events(rows):
    for mark, data, _home, _thread in rows:
        assert mark == contract.PREPARED_COMPACTION_METRIC
        assert contract.counter_dimensions_are_valid(contract.PREPARED_COMPACTION_METRIC, data), data
    return sorted(
        (d["event"], d["origin"], d["reason"], d["failure_class"], d["wait_bucket"]) for _m, d, _h, _t in rows
    )


def _run_pass(cc, msgs, origin):
    thread = pc.maybe_prepare(_agent(cc), msgs, origin=origin)
    assert thread is not None
    thread.join(5.0)


def test_pass_and_splice_outcomes_are_counted_in_the_owning_profile(tmp_path, marks):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    owner = tmp_path / "owner"
    token = set_hermes_home_override(owner)
    try:
        msgs = _messages(30)
        spliced = _compressor()
        _run_pass(spliced, msgs, "tool-batch")
        spliced.compress(_grow(msgs, 4), current_tokens=spliced.threshold_tokens + 1)
        spliced.prepared_compaction.consumed()

        memory = _compressor()
        _run_pass(memory, msgs, "turn-end")
        memory.compress(msgs, current_tokens=memory.threshold_tokens + 1, memory_context="provider note")

        moved = _compressor()
        _run_pass(moved, msgs, "tool-batch")
        moved._session_id = "S2"
        moved.compress(msgs, current_tokens=moved.threshold_tokens + 1)

        reset = _compressor()
        _run_pass(reset, msgs, "tool-batch")
        reset.on_session_reset()
    finally:
        reset_hermes_home_override(token)

    pass_rows = [("pass_completed", "tool_batch", "none", "none", "none"),
                 ("pass_started", "tool_batch", "none", "none", "none")]
    assert _events(marks) == sorted([
        *pass_rows, ("used", "none", "none", "none", "none"),
        ("pass_completed", "turn_end", "none", "none", "none"), ("pass_started", "turn_end", "none", "none", "none"),
        ("auto_disabled", "none", "provider_context", "none", "none"),
        ("discarded", "none", "provider_context", "none", "none"),
        *pass_rows, ("discarded", "none", "other_session", "none", "none"),
        *pass_rows, ("discarded", "none", "user_reset", "none", "none"),
    ])
    assert {home for _m, _d, home, _t in marks} == {str(owner)}, "every row lands in the owning profile"
    assert {t for _m, d, _h, t in marks if d["event"] == "pass_completed"} == {"compaction-prepare"}


def test_waste_modes_say_why(monkeypatch, marks):
    from agent.auxiliary_client import aux_stream_deadline
    from agent.compaction.ui.telemetry import _emit_compression_attempt_telemetry
    import agent.compaction.context_compressor as module

    msgs = _messages(30)
    # A compaction gives up waiting on a pass that runs past the host's deadline; the pass is told why it stops.
    slow = _compressor()
    slow.gate = threading.Event()
    running = pc.maybe_prepare(_agent(slow), msgs, origin="tool-batch")
    with aux_stream_deadline(time.monotonic() + 0.2):
        slow.compress(msgs, current_tokens=slow.threshold_tokens + 1)
    running.join(5.0)

    # A compaction that spliced the prepared summary and then did not commit.
    spliced = _compressor()
    _run_pass(spliced, msgs, "turn-end")
    spliced.compress(msgs, current_tokens=spliced.threshold_tokens + 1)
    attempt = spliced._last_compression_telemetry
    assert attempt["prepared_summary"] is True
    # A pre-commit cancel restores the previous attempt's telemetry (no prepared_summary) before the record.
    spliced._last_compression_telemetry = spliced._active_compression_telemetry = {"attempt_id": "previous"}
    _emit_compression_attempt_telemetry(
        type("Agent", (), {"context_compressor": spliced, "session_id": "S1"})(), started_at=time.monotonic(),
        commit_status="aborted", split_status="aborted", failure_class="session_split_failed",
        attempt_seed={"attempt_id": attempt["attempt_id"], "session_id": "S1", "trigger_source": "auto"},
    )

    # A session boundary that wakes a waiting compaction is one discard, counted by the boundary.
    woken = _compressor()
    woken.gate = threading.Event()
    before = len(marks)
    running = pc.maybe_prepare(_agent(woken), msgs, origin="tool-batch")
    threading.Timer(0.2, woken.prepared_compaction.discard, args=("session reset",)).start()
    woken.compress(msgs, current_tokens=woken.threshold_tokens + 1)
    woken.gate.set()
    running.join(5.0)
    woken_rows = _events(marks[before:])
    assert [row for row in woken_rows if row[0] == "discarded"] == [
        ("discarded", "none", "session_boundary", "none", "none"),
    ]

    # A boundary between the pass publishing and the woken wait reading it: one discard, by the boundary.
    raced = _compressor()
    raced.gate = threading.Event()
    running = pc.maybe_prepare(_agent(raced), msgs, origin="tool-batch")
    state, real_await = raced.prepared_compaction, raced.prepared_compaction._await

    def publish_then_discard(pending):
        raced.gate.set()
        assert pending.done.wait(5)  # the pass published its summary
        state.discard("session reset")  # dropped before the wait reads it
        return real_await(pending)

    state._await = publish_then_discard
    before = len(marks)
    raced.compress(msgs, current_tokens=raced.threshold_tokens + 1)
    running.join(5.0)
    assert [row for row in _events(marks[before:]) if row[0] == "discarded"] == [
        ("discarded", "none", "session_boundary", "none", "none"),
    ]

    # A compaction that took the summary and then aborted before splicing it: counted at the next touch.
    aborted = _compressor()
    _run_pass(aborted, msgs, "tool-batch")
    held = aborted.prepared_compaction._entry
    taken = aborted.prepared_compaction.take(msgs, held.session_id, held.compress_start, eligible=True)
    assert taken is not None
    before = len(marks)
    aborted.on_session_end(held.session_id, msgs)
    assert [row for row in _events(marks[before:]) if row[0] == "discarded"] == [
        ("discarded", "none", "compaction_aborted", "none", "none"),
    ]

    # A pass whose summary call fails with a terminal access error.
    failed = _compressor()
    monkeypatch.setattr(type(failed), "_generate_summary", module.ContextCompressor._generate_summary)
    denied = RuntimeError("invalid api key")
    denied.status_code = 401
    monkeypatch.setattr(module, "call_llm", lambda **_kw: (_ for _ in ()).throw(denied))
    _run_pass(failed, msgs, "tool-batch")

    rows = _events(marks)
    # The wait itself is measured, but its bucket is wall time: a loaded host can push the 0.2s
    # deadline past 1s, so only the measured-not-"none" part is invariant.
    assert any(r[:4] == ("discarded", "none", "wait_timeout", "none") and r[4] != "none" for r in rows), rows
    assert ("pass_cancelled", "tool_batch", "wait_timeout", "none", "none") in rows
    assert ("compaction_failed", "none", "none", "session_split_failed", "none") in rows
    assert ("pass_failed", "tool_batch", "none", "summary_auth_failure", "none") in rows


def test_replacement_events_are_accepted_by_the_counter_and_export_schema(marks):
    from hermes_cli.observability.shared_metrics_prepared_compaction import record_prepared_compaction

    for event in ("left", "taken_over"):
        record_prepared_compaction(event)
    assert [row[0] for row in _events(marks)] == ["left", "taken_over"]
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    fields = schema["$defs"]["prepared_compaction_counter"]["properties"]["dimensions"]["properties"]
    assert {"left", "taken_over"} <= set(fields["event"]["enum"])
