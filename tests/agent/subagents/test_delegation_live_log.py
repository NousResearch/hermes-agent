"""Tests for agent/subagents/live_log.py — live subagent transcripts.

Covers:
- writer event rendering + truncation + append/flush semantics
- failure-swallowing when the target dir is unwritable
- the tool_progress_callback observe() demux (assistant/tool events in order)
- dispatch-time creation: paths pre-created with a header, manifest written
- retention pruning of stale live dirs
- delegate_task return-shape: live_transcripts in sync + background dispatch
"""

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.subagents import background
from agent.subagents import batch as batch_mod
from agent.subagents import live_log as dll
from agent.subagents.batch import _Batch
from agent.subagents.live_log import (
    LiveTranscriptWriter,
    create_live_transcripts,
    live_transcript_root,
    prune_stale_live_dirs,
    update_manifest_statuses,
    wrap_progress_callback,
)


# ---------------------------------------------------------------------------
# Writer unit tests
# ---------------------------------------------------------------------------


def test_writer_precreates_file_with_header():
    w = LiveTranscriptWriter("deleg_test1", 0, "do the thing", context="some ctx")
    assert w.path is not None and w.path.exists()
    text = w.path.read_text(encoding="utf-8")
    assert "Hermes subagent live transcript" in text
    assert "delegation: deleg_test1" in text
    assert "goal: do the thing" in text
    assert "kickoff" in text
    assert "some ctx" in text
    # Lives under the hermes cache/delegation/live root, named task-<n>.log
    assert w.path.name == "task-0.log"
    assert w.path.parent.name == "deleg_test1"
    assert w.path.parent.parent == live_transcript_root()


def test_stream_deltas_buffer_and_flush_as_one_line():
    w = LiveTranscriptWriter("deleg_stream", 0, "g")
    w.add_stream_delta("Hello ")
    w.add_stream_delta("world, ")
    w.add_stream_delta("streaming.")
    # Not yet flushed
    assert "Hello world" not in w.path.read_text(encoding="utf-8")
    w.flush_stream()
    text = w.path.read_text(encoding="utf-8")
    assert "Hello world, streaming." in text
    # tool_start also flushes pending stream text first
    w.add_stream_delta("more text")
    w.tool_start("read_file", "foo.py")
    text = w.path.read_text(encoding="utf-8")
    assert text.index("more text") < text.index("-> read_file")


# ---------------------------------------------------------------------------
# observe() demux — the tool_progress_callback seam
# ---------------------------------------------------------------------------


def test_observe_maps_child_callback_events_to_lines():
    w = LiveTranscriptWriter("deleg_observe", 0, "g")
    w.observe("subagent.start", preview="kick off the goal")
    w.observe("_thinking", "first line of thinking")
    w.observe("reasoning.available", "_thinking", "deep reasoning text", None)
    w.observe("tool.started", "terminal", "ls /tmp", {"command": "ls /tmp"})
    w.observe("tool.completed", "terminal", None, None,
              duration=0.5, is_error=False, result="ok output")
    w.observe("subagent.text", preview="final reply ")
    w.observe("subagent.text", preview="streamed in parts")
    w.observe("subagent.complete", preview="short", status="completed",
              duration_seconds=3.2, summary="did the thing")
    text = w.path.read_text(encoding="utf-8")
    assert "kick off the goal" in text
    assert "first line of thinking" in text
    assert "deep reasoning text" in text
    assert "-> terminal(ls /tmp)" in text
    assert "terminal ok 0.5s: ok output" in text
    assert "final reply streamed in parts" in text
    assert "status=completed" in text
    assert "did the thing" in text


def test_finalize_records_budget_exhaustion_and_errors():
    w = LiveTranscriptWriter("deleg_final", 0, "g")
    w.finalize({"status": "failed", "exit_reason": "max_iterations",
                "error": "Subagent did not produce a response."})
    text = w.path.read_text(encoding="utf-8")
    assert "end status=failed" in text
    assert "exit_reason=max_iterations" in text
    assert "iteration budget exhausted" in text
    assert "did not produce a response" in text


def test_wrap_progress_callback_tees_and_preserves_inner():
    w = LiveTranscriptWriter("deleg_wrap", 0, "g")
    seen = []

    def inner(event_type, tool_name=None, preview=None, args=None, **kw):
        seen.append((event_type, tool_name))

    inner_flushed = []
    inner._flush = lambda: inner_flushed.append(True)

    cb = wrap_progress_callback(inner, w)
    cb("tool.started", "terminal", "echo hi", None)
    cb("_thinking", "pondering")
    assert seen == [("tool.started", "terminal"), ("_thinking", "pondering")]
    text = w.path.read_text(encoding="utf-8")
    assert "-> terminal(echo hi)" in text and "pondering" in text
    # _flush contract preserved
    cb._flush()
    assert inner_flushed == [True]


def test_wrap_progress_callback_writer_failure_does_not_block_inner():
    w = LiveTranscriptWriter("deleg_wfail", 0, "g")
    w.observe = MagicMock(side_effect=RuntimeError("disk on fire"))
    seen = []
    cb = wrap_progress_callback(lambda *a, **k: seen.append(a), w)
    cb("tool.started", "terminal", "x", None)  # must not raise
    assert len(seen) == 1


# ---------------------------------------------------------------------------
# Dispatch-time creation + manifest + retention
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# delegate_task return-shape integration
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Credential redaction
# ---------------------------------------------------------------------------
#
# These transcripts land under ``cache/delegation``, which delegate_tool mounts
# READ-ONLY into remote terminal backends — so a line written here is readable
# from inside the sandbox. The rendered events are exactly the secret-bearing
# surfaces (tool args, tool results, streamed assistant text), and every other
# sink for that data already routes through the canonical redactor.

_BEARER = "sk-ant-api03-" + "R" * 24
_ENV_KEY = "sk-proj-" + "L" * 24
_AWS = "wJalrXUtnFEMIK7MDENG" + "bPxRfiCY"


def test_tool_args_are_redacted_before_hitting_disk():
    w = LiveTranscriptWriter("deleg_redact_args", 0, "g")
    w.observe(
        "tool.started",
        "terminal",
        f'curl -H "Authorization: Bearer {_BEARER}" https://api.internal',
        None,
    )
    body = w.path.read_text(encoding="utf-8")
    assert _BEARER not in body
    assert "terminal" in body, "redaction must not gut the operational detail"


def test_tool_results_are_redacted_before_hitting_disk():
    w = LiveTranscriptWriter("deleg_redact_result", 0, "g")
    w.observe(
        "tool.completed",
        "terminal",
        None,
        None,
        result=f"OPENAI_API_KEY={_ENV_KEY}\nAWS_SECRET_ACCESS_KEY={_AWS}",
        duration=0.4,
    )
    body = w.path.read_text(encoding="utf-8")
    assert _ENV_KEY not in body
    assert _AWS not in body
    assert "OPENAI_API_KEY" in body, "key NAMES stay — only the values are masked"


def test_streamed_assistant_text_is_redacted():
    w = LiveTranscriptWriter("deleg_redact_stream", 0, "g")
    w.observe("subagent.text", None, f"the key is {_ENV_KEY}")
    w.flush_stream()
    assert _ENV_KEY not in w.path.read_text(encoding="utf-8")


def test_goal_header_is_redacted():
    """The header bypasses event(); a pasted key in the goal must not survive."""
    w = LiveTranscriptWriter("deleg_redact_goal", 0, f"deploy using {_BEARER}")
    body = w.path.read_text(encoding="utf-8")
    assert _BEARER not in body
    assert "deploy using" in body


def test_manifest_goal_is_redacted():
    """manifest.json shares the mounted dir with the .log files.

    Redacting the log header while ``_write_manifest`` serialises the same goal
    verbatim would leave the credential exposed one file over — both sinks in
    ``cache/delegation/live/<id>/`` are readable from inside a sandbox.
    """
    delegation_id, _writers, _paths = create_live_transcripts(
        [{"goal": f"deploy using {_BEARER}"}]
    )

    manifest = json.loads(
        (live_transcript_root() / delegation_id / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    goal = manifest["tasks"][0]["goal"]

    assert _BEARER not in goal
    assert "deploy using" in goal, "redaction must not blank the goal entirely"


# ---------------------------------------------------------------------------
# Explicit profile home (#91996)
# ---------------------------------------------------------------------------

def test_explicit_home_pins_transcripts_across_raw_thread_boundary(tmp_path, monkeypatch):
    """Ambient resolve falls through to process HERMES_HOME when the session's
    ContextVar override is dropped by a raw threading.Thread boundary; an
    explicit home keeps transcripts + manifest under the originating profile."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    process_home = tmp_path / "process-default"
    session_home = tmp_path / "session-profile"
    process_home.mkdir()
    session_home.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(process_home))
    token = set_hermes_home_override(session_home)
    out = {}
    try:
        def worker():
            _id, _writers, paths = create_live_transcripts(
                [{"goal": "profile-pinned repro"}], home=session_home,
            )
            out["paths"] = paths

        t = threading.Thread(target=worker)
        t.start()
        t.join()
    finally:
        reset_hermes_home_override(token)

    expected_root = session_home / "cache" / "delegation" / "live"
    assert out["paths"], "transcripts were created"
    for p in out["paths"]:
        assert Path(p).is_relative_to(expected_root), p
    deleg_dir = Path(out["paths"][0]).parent
    manifest = json.loads((deleg_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_count"] == 1


def test_manifest_update_uses_same_explicit_home(tmp_path, monkeypatch):
    """update_manifest_statuses must resolve the manifest through the same
    explicit home create used, or the status write is silently lost."""
    ambient_home = tmp_path / "other-profile"
    ambient_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(ambient_home))

    home = tmp_path / "own-profile"
    home.mkdir()

    deleg_id, _writers, paths = create_live_transcripts(
        [{"goal": "pin me"}], home=home,
    )
    update_manifest_statuses(
        deleg_id,
        [{"task_index": 0, "status": "completed"}],
        home=home,
    )
    manifest = json.loads(
        (Path(paths[0]).parent / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["tasks"][0]["status"] == "completed"


def test_a_reused_id_keeps_the_id_but_not_the_other_calls_files(tmp_path):
    """A second call drawing an ID whose directory exists keeps the ID for the admission check and gets no
    writers, so neither its header nor its refusal can replace the first call's progress."""
    deleg_id, _writers, paths = create_live_transcripts([{"goal": "original"}], delegation_id="deleg_reused", home=tmp_path)
    directory = Path(paths[0]).parent
    before = {p.name: p.read_bytes() for p in directory.iterdir()}

    assert create_live_transcripts([{"goal": "duplicate"}], delegation_id=deleg_id, home=tmp_path) == (
        deleg_id, [None], [])
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before


def test_manifest_records_inherited_child_model(tmp_path):
    """With delegation.model blank the dispatch-time model is None; the manifest must still name what ran (#123452)."""
    deleg_id, _writers, paths = create_live_transcripts([{"goal": "a"}, {"goal": "b"}], home=tmp_path)
    update_manifest_statuses(deleg_id, [{"task_index": 0, "status": "completed", "model": "parent/model"},
                                        {"task_index": 1, "status": "completed", "model": "parent/model"}], home=tmp_path)
    manifest = json.loads((Path(paths[0]).parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "parent/model"
    assert [t["model"] for t in manifest["tasks"]] == ["parent/model", "parent/model"]


def test_parent_without_session_db_warns_and_skips_pin(caplog):
    """A parent with no persistence handle cannot be pinned; the skip must be
    observable (ambient fallback is the #91996 failure mode), not silent."""
    import logging as _logging

    from agent.subagents.spawn import _parent_live_home

    parent = MagicMock(spec=[])  # no persistence attribute at all

    with caplog.at_level(_logging.WARNING, logger="agent.subagents.spawn"):
        assert _parent_live_home(parent) is None
    assert any("home pinning skipped" in r.getMessage() for r in caplog.records), (
        "the ambient fallback must leave a warning trace"
    )


def test_parent_session_db_pins_home():
    from agent.subagents.spawn import _parent_live_home

    parent = MagicMock(spec=["persistence"])
    parent.persistence.scope.profile_dir = Path("/prof")

    assert _parent_live_home(parent) == Path("/prof")


def test_prune_sweeps_the_pinned_root_not_ambient(tmp_path, monkeypatch):
    """Retention must clean where the dispatch writes: stale dirs under the
    pinned home are removed by that home's dispatches; a stale dir under the
    ambient root is NOT this dispatch's business."""
    ambient_home = tmp_path / "ambient"
    pinned_home = tmp_path / "pinned"
    ambient_home.mkdir()
    pinned_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(ambient_home))

    stale_age = time.time() - (dll.LIVE_RETENTION_DAYS + 1) * 86400
    stale_pinned = pinned_home / "cache" / "delegation" / "live" / "old-deleg"
    stale_pinned.mkdir(parents=True)
    os.utime(stale_pinned, (stale_age, stale_age))
    stale_ambient = (
        ambient_home / "cache" / "delegation" / "live" / "other-profile-deleg"
    )
    stale_ambient.mkdir(parents=True)
    os.utime(stale_ambient, (stale_age, stale_age))

    create_live_transcripts([{"goal": "sweep my own root"}], home=pinned_home)

    assert not stale_pinned.exists(), "pinned home's own stale dir must be pruned"
    assert stale_ambient.exists(), "ambient root is not this dispatch's root"


def test_manifest_includes_model_and_provider():
    """The manifest.json should record the model and provider used for the delegation."""
    delegation_id, _writers, _paths = create_live_transcripts(
        [{"goal": "task 1"}, {"goal": "task 2"}],
        model="openrouter/gpt-4o",
        provider="openrouter",
    )

    manifest = json.loads(
        (live_transcript_root() / delegation_id / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["model"] == "openrouter/gpt-4o"
    assert manifest["provider"] == "openrouter"
    # tasks array should not be affected
    assert len(manifest["tasks"]) == 2




def test_no_file_in_the_dispatch_directory_carries_the_raw_key():
    """Whole-directory sweep: every artefact dispatch writes is covered."""
    delegation_id, _writers, _paths = create_live_transcripts(
        [{"goal": f"deploy using {_BEARER}"}, {"goal": "second task"}]
    )

    directory = live_transcript_root() / delegation_id
    written = sorted(p.name for p in directory.iterdir())

    assert "manifest.json" in written
    assert any(name.endswith(".log") for name in written)
    for path in directory.iterdir():
        assert _BEARER not in path.read_text(encoding="utf-8"), (
            f"{path.name} leaked the credential"
        )


def test_redaction_covers_every_helper_via_the_event_chokepoint():
    """Any helper that reaches disk goes through event(), so all are covered."""
    w = LiveTranscriptWriter("deleg_redact_all", 0, "g")
    w.assistant_text(f"a {_ENV_KEY}")
    w.thinking(f"b {_ENV_KEY}")
    w.tool_start("terminal", f"c {_ENV_KEY}")
    w.tool_result("terminal", result=f"d {_ENV_KEY}")
    w.marker(f"e {_ENV_KEY}")
    w.finalize({"status": "error", "error": f"f {_ENV_KEY}"})
    body = w.path.read_text(encoding="utf-8")
    assert _ENV_KEY not in body, "a write path escaped the redactor"


def test_benign_transcript_content_is_untouched():
    """Redaction must not mangle ordinary transcript text."""
    w = LiveTranscriptWriter("deleg_redact_benign", 0, "refactor the parser")
    w.observe("tool.started", "read_file", "src/parser.py", None)
    w.observe("tool.completed", "read_file", None, None, result="def parse(x): ...", duration=1.5)
    body = w.path.read_text(encoding="utf-8")
    assert "src/parser.py" in body
    assert "def parse(x)" in body
    assert "refactor the parser" in body


# ---------------------------------------------------------------------------
# Index alignment: writers (aligned) vs paths (compressed) when a writer init fails
#
# create_live_transcripts drops a task whose writer failed to initialize from the returned
# ``paths`` list, but ``writers`` keeps a None in that slot. Every task-indexed consumer
# (manifest, result entries, early failure notices, a group's transcript list) must read
# ``writers``: indexing the compressed list names a sibling's log or nothing.
# ---------------------------------------------------------------------------


def test_manifest_logs_stay_index_aligned_when_a_writer_fails(monkeypatch, tmp_path):
    """With task 0's writer dead, task 0 gets no log and tasks 1/2 keep their OWN logs — not
    shifted-by-one labels. The manifest is host-owned, so it is written regardless of whether
    the parent's terminal can read the files."""
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    orig_init = LiveTranscriptWriter.__init__

    def flaky_init(self, delegation_id, task_index, goal, context=None, root=None):
        if task_index == 0:
            root = blocker / "d"  # a file sits here: mkdir fails -> path=None
        orig_init(self, delegation_id, task_index, goal, context=context, root=root)

    monkeypatch.setattr(LiveTranscriptWriter, "__init__", flaky_init)
    delegation_id, writers, paths = create_live_transcripts(
        [{"goal": "a"}, {"goal": "b"}, {"goal": "c"}]
    )

    assert delegation_id is not None
    assert writers[0] is None and all(w is not None for w in writers[1:])
    assert len(paths) == 2  # compressed: fine for display-only consumers

    manifest = json.loads(
        (live_transcript_root() / delegation_id / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    logs = [t["log"] for t in manifest["tasks"]]
    assert logs[0] is None
    assert Path(logs[1]).name == "task-1.log"
    assert Path(logs[2]).name == "task-2.log"


def _parent():
    return SimpleNamespace(
        session_id="parent",
        _current_task_id=None,
        _active_children=[],
        _active_children_lock=threading.Lock(),
        _touch_activity=lambda _desc: None,
        _interrupt_requested=False,
    )


def _aligned_batch(children, *, live_paths=None):
    """Three-task call whose task-0 writer failed: writers aligned, paths compressed."""
    delegation_id = "deleg_align_dispatch"
    writers = [None,
               LiveTranscriptWriter(delegation_id, 1, "g1"),
               LiveTranscriptWriter(delegation_id, 2, "g2")]
    tasks = [{"goal": "a"}, {"goal": "b"}, {"goal": "c"}]
    if live_paths is None:
        live_paths = [str(w.path) for w in writers if w is not None]  # compressed, as produced
    return _Batch(
        task_list=tasks, children=children,
        parent_agent=_parent(), creds={"model": "test"}, context=None, top_role="leaf",
        max_children=3, live_deleg_id=None, live_writers=writers, live_paths=live_paths,
        origin_wake_sid="", origin_ui_session_id="", origin_owner_transport=None,
        origin_owner_session_record=None, origin_session_history_delivery=False,
        overall_start=time.monotonic(),
    )


def _completed(i, task, child):
    return {"task_index": i, "status": "completed", "summary": "done",
            "error": None, "api_calls": 0, "duration_seconds": 0}


def test_dispatch_labels_transcripts_from_aligned_writers(monkeypatch):
    """Per-entry ``live_transcript`` labels and the combined ``live_transcripts`` list come from
    the aligned ``live_writers``: indexing the compressed ``live_paths`` shifts every label past
    the first failure and silently drops the last task's transcript."""
    children = [(i, {"goal": g}, SimpleNamespace(_delegate_role="leaf")) for i, g in enumerate("abc")]
    batch = _aligned_batch(children)
    batch.run_child = _completed
    monkeypatch.setattr(batch_mod, "_finalize_child_results", lambda *a, **k: None)

    combined = batch_mod._execute_and_aggregate(batch)

    by_index = {r["task_index"]: r for r in combined["results"]}
    assert by_index[0].get("live_transcript") is None
    assert Path(by_index[1]["live_transcript"]).name == "task-1.log"
    assert Path(by_index[2]["live_transcript"]).name == "task-2.log"
    assert [Path(p).name for p in combined["live_transcripts"]] == ["task-1.log", "task-2.log"]


def test_group_unit_holding_only_task_2_lists_exactly_its_own_log(monkeypatch):
    """A per-group unit carries a subset of the call's children. With only task 2 selected, the
    compressed lookup (``live_paths[2]``, out of range) drops the locator; the aligned one returns
    exactly task-2.log."""
    children = [(2, {"goal": "c"}, SimpleNamespace(_delegate_role="leaf"))]
    batch = _aligned_batch(children)
    batch.run_child = _completed
    monkeypatch.setattr(batch_mod, "_finalize_child_results", lambda *a, **k: None)

    combined = batch_mod._execute_and_aggregate(batch)

    assert [Path(p).name for p in combined["live_transcripts"]] == ["task-2.log"]
    assert Path(combined["results"][0]["live_transcript"]).name == "task-2.log"


def test_detached_early_failure_notice_names_the_failed_tasks_own_log(monkeypatch):
    """A child of a still-running detached unit reports its failure before the slowest sibling
    finishes; its notice must point at ITS log. With task 0's writer dead the compressed lookup
    hands task 1 its sibling's task-2.log."""
    notices = []
    release = threading.Event()

    def run_child(i, task, child):
        if i == 1:
            return {"task_index": 1, "status": "error", "error": "boom", "duration_seconds": 0.0}
        release.wait(5)
        return _completed(i, task, child)

    children = [(i, {"goal": g}, SimpleNamespace(_delegate_role="leaf")) for i, g in enumerate("abc")]
    batch = _aligned_batch(children)
    batch.unit_id = "deleg_align_dispatch-0"
    batch.run_child = run_child
    monkeypatch.setattr(batch_mod, "_record_finished_child", lambda *a, **k: "delivered")
    monkeypatch.setattr(batch_mod, "_report_child_done", lambda *a, **k: None)
    monkeypatch.setattr(
        background, "push_task_failure_notice",
        lambda unit_id, entry, *, n_tasks: notices.append(entry) or release.set(),
    )

    results: list = []
    batch_mod._run_children_parallel(batch, results, honor_parent_interrupt=False)

    assert len(notices) == 1 and notices[0]["task_index"] == 1
    assert Path(notices[0]["live_transcript"]).name == "task-1.log"
    assert [r["status"] for r in results] == ["completed", "error", "completed"]


def test_visible_live_path_keeps_the_visibility_gate_and_the_alignment():
    """``live_paths`` emptied up front is the visibility decision for a parent that cannot read the
    host files (nonpersistent Docker, see test_delegate_combined_delegation_id): the writers stay
    for finalize + manifest, but no path leaves the host. With paths visible, the lookup follows the
    aligned writers: a dead writer yields None, never a sibling's log."""
    children = [(i, {"goal": g}, SimpleNamespace(_delegate_role="leaf")) for i, g in enumerate("abc")]
    gated = _aligned_batch(children, live_paths=[])
    assert gated.live_writers[1] is not None  # host writers retained
    assert [gated.visible_live_path(i) for i in range(3)] == [None, None, None]

    batch = _aligned_batch(children)
    assert batch.visible_live_path(0) is None
    assert Path(batch.visible_live_path(1)).name == "task-1.log"
    assert Path(batch.visible_live_path(2)).name == "task-2.log"
    assert batch.visible_live_path(7) is None and batch.visible_live_path(-1) is None
    assert batch.visible_live_path("1") is None
