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

from agent import prepared_compaction as pc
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
    # A pre-upgrade row also predates the later group chat counts and hosting.
    before_upgrade = {
        k: v for k, v in current.items()
        if k not in {"compression_prepare_ahead", "hosting"} and not k.startswith("group_chat_")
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
    from agent.conversation_compression_telemetry import _emit_compression_attempt_telemetry
    import agent.context_compressor as module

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


def _clocked_agent(cc, confidence):
    """An agent whose local prompt-cache clock says its chat runs on a 1h entry, with *confidence*."""
    from agent.prompt_cache_clock import CacheEvent, _route_key

    agent = _agent(cc)
    agent.provider, agent.base_url, agent.model, agent.session_id = "openrouter", "https://openrouter.ai/api/v1", "m", "S1"
    route = _route_key(agent.provider, agent.base_url, agent.model)
    agent._prompt_cache_clock = CacheEvent(
        route=route, destination=route, route_class="openrouter_claude", requested_ttl="1h", sent_at=time.time(),
        read_tokens=0, write_tokens=4800, tier="1h", confidence=confidence, reason="test", session_id="S1",
        guaranteed_until=time.time() + 3000)
    return agent


def _outcomes(rows):
    return [
        (d["event"], d["reason"], d["cache_tier"], d["ready_age_bucket"], d["summary_bucket"] != "none")
        for _m, d, _h, _t in rows if d["event"] in {"used", "discarded", "saved"}
    ]


def test_each_prepared_summary_outcome_names_its_cache_tier_pause_and_cost(marks):
    """Replays a short and a long pause, a compaction that cancels after taking the summary, and a threshold
    crossed while the pass still runs: every completed summary ends in ONE outcome row carrying the tier it was
    prepared under (unknown and no-cache kept apart), how long it sat ready, and that it cost a summary call
    (the saved wait when used, the wasted work when discarded). Measuring adds no model call."""
    from dataclasses import replace

    msgs = _messages(30)
    compressors = []

    def pass_on(agent, *, gate=False):
        cc = agent.context_compressor
        compressors.append(cc)
        cc.gate = threading.Event() if gate else None
        thread = pc.maybe_prepare(agent, msgs, origin="tool-batch")
        assert thread is not None
        if not gate:
            thread.join(5.0)
        return thread

    short = _compressor()
    pass_on(_clocked_agent(short, "declared"))
    short.compress(msgs, current_tokens=short.threshold_tokens + 1)

    long_pause = _compressor()
    pass_on(_clocked_agent(long_pause, "proven"))
    state = long_pause.prepared_compaction
    state._entry = replace(state._entry, ready_at=time.time() - 2 * 3600)  # the user came back two hours later
    saved = pc._from_saved_row(pc._saved_row(state._entry))
    assert (saved.cache_tier, saved.ready_at) == ("1h", state._entry.ready_at), "a saved summary keeps them"
    long_pause.compress(msgs, current_tokens=long_pause.threshold_tokens + 1)

    cancelled = _compressor()
    pass_on(_clocked_agent(cancelled, "assumed"))  # an assumed tier is no tier
    held = cancelled.prepared_compaction._entry
    assert cancelled.prepared_compaction.take(msgs, held.session_id, held.compress_start, eligible=True)
    cancelled.on_session_end(held.session_id, msgs)  # the compaction that took it never spliced

    crossing = _compressor()
    running = pass_on(_agent(crossing), gate=True)  # a chat that never touched a cache
    threading.Timer(0.2, crossing.gate.set).start()
    crossing.compress(msgs, current_tokens=crossing.threshold_tokens + 1)
    running.join(5.0)

    assert sorted(_outcomes(marks)) == sorted([
        ("used", "none", "1h", "lt_1m", True),
        ("used", "none", "1h", "1h_to_24h", True),
        ("discarded", "compaction_aborted", "unknown", "lt_1m", True),
        ("used", "none", "none", "lt_1m", True),
    ])
    completed = [d for _m, d, _h, _t in marks if d["event"] == "pass_completed"]
    assert len(completed) == len(_outcomes(marks)) == 4, "each prepared summary is attributed once"
    assert all(d["summary_bucket"] == d["cache_tier"] == d["ready_age_bucket"] == "none" for d in completed)
    crossing_used = [d for _m, d, _h, _t in marks if d["event"] == "used" and d["cache_tier"] == "none"]
    assert crossing_used[0]["wait_bucket"] != "none", "the crossing compaction waited on the running pass"
    assert [len(cc.calls) for cc in compressors] == [1, 1, 1, 1], "one summary call per pass, none for measuring"
    before_fields = {k: v for k, v in completed[0].items() if k not in {"cache_tier", "ready_age_bucket", "summary_bucket"}}
    assert contract.counter_dimensions_are_valid(contract.PREPARED_COMPACTION_METRIC, before_fields), "older rows drain"


class _HostClock:
    """``prepared_compaction``'s view of time with a host that can sleep and a user who can walk away:
    ``slept`` pushes ``time.monotonic`` past the awake clock (Windows' monotonic counts sleep), ``away``
    pushes the wall clock only. The awake clock is the real one."""

    def __init__(self):
        self.slept = self.away = 0.0

    def monotonic(self):
        return time.monotonic() + self.slept

    def time(self):
        return time.time() + self.away + self.slept

    def __getattr__(self, name):
        return getattr(time, name)


def _clock_on(agent, tier, confidence):
    """Give a real agent a live prompt-cache clock on *tier* for its own session, generation and route."""
    from agent.prompt_cache_clock import CacheEvent, context_witness

    session_id, generation, mark, route = context_witness(agent)
    agent._prompt_cache_clock = CacheEvent(
        route=route, destination=route, route_class="anthropic_spec", requested_ttl=tier, sent_at=time.time(),
        read_tokens=0, write_tokens=4800, tier=tier, confidence=confidence, reason="test", session_id=session_id,
        generation=generation, guaranteed_until=time.time() + 300)
    agent._prompt_cache_compression_mark = mark
    assert pc._cache_tier(agent) == (tier if confidence in ("proven", "declared") else "unknown")


@pytest.mark.parametrize("saved_by", [
    "this_build", "older_build", "tampered", "overflowed", "nonfinite", "overflowed_metrics_off",
])
def test_a_saved_summary_keeps_its_tier_pause_and_awake_cost_through_a_real_restore_and_splice(
    tmp_path, monkeypatch, marks, saved_by,
):
    """A real agent prepares a summary on a proven 1h cache while the host sleeps an hour mid-pass, closes
    (saved on the session row), and a NEW agent of the session on another tier splices it two hours later.
    The saved and used rows carry the pass's own tier, its awake cost (not the sleep) and the real pause; a
    row an older build saved reads unknown/none, and a tampered row never leaks its text or numbers. A saved
    timing JSON cannot hold as a usable number (an integer too large for a float, a non-finite value) reads as
    absent field by field, metrics on or off: the summary is still restored and spliced, never rewritten."""
    jsonschema = pytest.importorskip("jsonschema")
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
    from tests.agent.test_prepared_compaction import _grow
    from tests.agent.test_prepared_compaction_saved import _stub_summaries
    from tests.agent.test_prepared_compaction_would_grow import _agent as _real_agent
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    host = _HostClock()
    monkeypatch.setattr(pc, "time", host)
    db = storage_handle(tmp_path)
    seed_session(db, "S-SAVED", "test")
    msgs = _messages(30)[1:]

    first, calls = _real_agent(db, "S-SAVED"), []
    _clock_on(first, "1h", "proven")
    _stub_summaries(first, calls)
    summarise = first.context_compressor._generate_summary

    def sleeping_summary(turns, **kw):
        host.slept += 3600.0  # the laptop lid closed for an hour while the summary streamed
        return summarise(turns, **kw)

    first.context_compressor._generate_summary = sleeping_summary
    pc.maybe_prepare(first, msgs, origin="tool-batch").join(5.0)
    first.close()
    saved_row = db.sessions.get_model_config_value("S-SAVED", pc.SAVED_SUMMARY_KEY)
    assert saved_row["cache_tier"] == "1h" and saved_row["summary_seconds"] < 60, saved_row
    if saved_by.startswith(("overflowed", "nonfinite")):
        huge = int("1" + "0" * 309)  # a JSON integer: json.loads returns it as an int no float can hold
        bad = (huge, huge) if saved_by.startswith("overflowed") else (float("inf"), float("nan"))
        row = {**saved_row, "summary_seconds": bad[0], "ready_at": bad[1]}
        first.context_compressor._durable_write(
            "patch_session_model_config", "prepared summary", {pc.SAVED_SUMMARY_KEY: row})
        if saved_by.endswith("_metrics_off"):
            from hermes_cli.observability import relay_shared_metrics

            monkeypatch.setattr(relay_shared_metrics, "enabled", lambda: False)
            marks.clear()
    elif saved_by != "this_build":
        row = {k: v for k, v in saved_row.items() if k not in {"cache_tier", "summary_seconds", "ready_at"}}
        if saved_by == "tampered":
            row.update(cache_tier=["S-SAVED secret"], summary_seconds="12.5s", ready_at=True)
        first.context_compressor._durable_write(
            "patch_session_model_config", "prepared summary", {pc.SAVED_SUMMARY_KEY: row})

    host.away += 2 * 3600.0  # the user comes back two hours later, on an agent whose clock says 5m
    second, calls = _real_agent(db, "S-SAVED"), []
    _clock_on(second, "5m", "declared")
    _stub_summaries(second, calls)
    compressed, _ = second._compress_context(_grow(msgs, 6), "sys", approx_tokens=21_000, task_id="S-SAVED")
    assert ["PREPARED" in m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)] == [True]
    assert calls == [], "the restored summary was spliced, not rewritten"
    if saved_by.endswith("_metrics_off"):
        assert marks == [], "measurement off records nothing"
        return

    rows = [d for m, d, _h, _t in marks if m == contract.PREPARED_COMPACTION_METRIC]
    outcome = {d["event"]: d for d in rows if d["event"] in {"saved", "used", "discarded"}}
    assert set(outcome) == {"saved", "used"}
    pick = ("cache_tier", "ready_age_bucket", "summary_bucket", "origin")
    assert tuple(outcome["saved"][k] for k in pick) == ("1h", "lt_1m", "lt_1s", "none")
    assert tuple(outcome["used"][k] for k in pick) == {
        "this_build": ("1h", "1h_to_24h", "lt_1s", "restored"),
        "older_build": ("unknown", "none", "none", "restored"),
        "tampered": ("unknown", "none", "none", "restored"),
        "overflowed": ("1h", "none", "none", "restored"),
        "nonfinite": ("1h", "none", "none", "restored"),
    }[saved_by]

    store = SharedMetricsStore(tmp_path / "metrics.sqlite3", tmp_path / "outbox")
    for data in rows:
        store.record_counter(contract.PREPARED_COMPACTION_METRIC, data, RESOURCE)
    legacy = {k: v for k, v in outcome["used"].items() if k not in {"cache_tier", "ready_age_bucket", "summary_bucket"}}
    store.record_counter(contract.PREPARED_COMPACTION_METRIC, legacy, RESOURCE)  # counted by an older build
    [package_path] = store.create_and_export_package()
    text = package_path.read_text(encoding="utf-8")
    jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(json.loads(text))
    assert "S-SAVED" not in text and "secret" not in text and "12.5" not in text, "no session text or raw seconds"


@pytest.mark.parametrize("schedule", ["publish_during_scan", "cancel_before_publish", "alternate_occupant"])
def test_a_pass_that_publishes_while_a_compaction_rejects_it_keeps_its_facts(monkeypatch, marks, schedule):
    """A 1h pass runs; a compaction whose covered prefix changed late (another durable message) snapshots the
    empty slot and the running pass, then checks the pass's window outside the lock. A barrier in that check lets
    the pass publish first: the compaction still rejects it (running_not_fit), and its one discard carries the
    completed summary's tier, pause and cost. Cancelled before publishing it carries none; a different summary
    in the slot is never attributed to this pass."""
    from dataclasses import replace

    cc = _compressor()
    msgs = _messages(30)
    for i, msg in enumerate(msgs):
        msg["message_uid"] = f"uid-{i}"
    monkeypatch.setattr(pc, "_cache_tier", lambda _agent: "1h")
    cc.gate = threading.Event()
    running = pc.maybe_prepare(_agent(cc), msgs, origin="tool-batch")
    state, pending = cc.prepared_compaction, cc.prepared_compaction._pending
    live = [dict(m) for m in msgs]
    live[pending.window.compress_end - 1]["message_uid"] = "uid-branched"
    real, scans = pc._mismatch, []

    def check(window, messages, session_id, start):
        verdict = real(window, messages, session_id, start)
        if window is pending.window and not scans:
            scans.append(verdict.code)
            if schedule != "cancel_before_publish":
                cc.gate.set()
                running.join(5.0)
                assert state._entry is pending.published is not None, "published during the check"
                if schedule == "alternate_occupant":
                    with state._lock:
                        state._entry = replace(state._entry, cache_tier="5m", summary_seconds=600.0)
        return verdict

    monkeypatch.setattr(pc, "_mismatch", check)
    cc.compress(live, current_tokens=cc.threshold_tokens + 1)
    cc.gate.set()
    running.join(5.0)

    rows = [d for _m, d, _h, _t in marks]
    events = [d["event"] for d in rows]
    [discard] = [d for d in rows if d["event"] == "discarded"]
    facts = (discard["reason"], discard["cache_tier"], discard["ready_age_bucket"], discard["summary_bucket"])
    assert scans == ["rewound"]
    assert facts == {
        "publish_during_scan": ("running_not_fit", "1h", "lt_1m", "lt_1s"),
        "cancel_before_publish": ("running_not_fit", "none", "none", "none"),
        "alternate_occupant": ("running_not_fit", "none", "none", "none"),
    }[schedule]
    assert ("pass_completed" in events) is (schedule != "cancel_before_publish")
    assert ("pass_cancelled" in events) is (schedule == "cancel_before_publish")
    assert state._entry is None and state._pending is None
    assert [c["worker"] for c in cc.calls].count(False) == 1, "the rejection still summarised inline"
