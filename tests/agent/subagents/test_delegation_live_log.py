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
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent.subagents import live_log as dll
from agent.subagents.live_log import (
    _STREAM_BUFFER_FLUSH_CHARS,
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


_PEM_LINE = "QUFBQUZBS0VGQUtFRkFLRUZBS0VGQUtFRkFLRUZBS0VGQUtFRkFLRUZBS0VGQUtF"
_PEM = "-----BEGIN " + "PRIVATE KEY-----\n" + "\n".join([_PEM_LINE] * 20) + "\n-----END " + "PRIVATE KEY-----"


@pytest.mark.parametrize(("secret", "part"), [(_ENV_KEY, _ENV_KEY[-16:]), (_PEM, _PEM_LINE)], ids=["key", "pem"])
@pytest.mark.parametrize("tail", ["", " and that is all " + "word " * 3000], ids=["reply-ends", "reply-goes-on"])
def test_a_streamed_secret_straddling_the_flush_cap_is_redacted(secret, part, tail):
    """The reply is written in capped lines: the half after the cut has nothing in front of it to match on."""
    w = LiveTranscriptWriter("deleg_redact_split", 0, "g")
    text = "word " * (_STREAM_BUFFER_FLUSH_CHARS // 5 - 4) + "the key is " + secret + tail
    for i in range(0, len(text), 3):
        w.add_stream_delta(text[i:i + 3])
    w.flush_stream()
    assert part not in w.path.read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "value"), [("x-api-key:", "Zq7" * 12), ("Cookie:", "session=" + "Zq7" * 12)],
                         ids=["api-key", "cookie"])
@pytest.mark.parametrize("before_cut", [0, 1, 20], ids=["at-the-value", "after-the-break", "in-the-value"])
def test_a_streamed_header_value_on_the_line_below_its_name_is_redacted(name, value, before_cut):
    """The log line is masked with its whitespace collapsed, so the cut has to be chosen on that text too."""
    w = LiveTranscriptWriter("deleg_redact_header", 0, "g")
    head = "send " + name + "\n"
    text = "a" * (_STREAM_BUFFER_FLUSH_CHARS - len(head) - before_cut - 1) + " " + head + value + "\nand that is all"
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert "Zq7Zq7" not in body
    assert f"send {name} ***" in body, "the name and its masked value share a line"


_PASSWORD = "Zq7Wx2Er5Ty8Ui1Op4As7Df0Gh3Jk6Lz8Xc1"
_OPTIONS = [f"opt{i}=val{i}" for i in range(9)]


@pytest.mark.parametrize("text", [
    "a" * (_STREAM_BUFFER_FLUSH_CHARS - 40) + " postgresql://db.example.com/app?" + "&".join(_OPTIONS) + "&password=" + _PASSWORD,
    "a" * (_STREAM_BUFFER_FLUSH_CHARS - 40) + " Host=db.example.com;" + ";".join(_OPTIONS) + ";Password=" + _PASSWORD + ";Timeout=30",
    "pwd=" + _PASSWORD + ";ApplicationName=" + "n" * (_STREAM_BUFFER_FLUSH_CHARS - 50) + ";Host=db.example.com;Database=app",
], ids=["url", "connection-string", "name-behind-the-cut"])
def test_a_streamed_password_far_from_what_names_it_is_redacted(text):
    """Both sides of a cut are written, so what makes the value a password must stay on its side."""
    w = LiveTranscriptWriter("deleg_redact_connstr", 0, "g")
    text += " and that is all " + "word " * 3000
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert _PASSWORD[8:] not in body
    assert "word word" in body


@pytest.mark.parametrize("before", ["", "word " * 900], ids=["short-reply", "long-reply"])
@pytest.mark.parametrize("end", ["finalize", "complete"])
def test_text_streamed_after_the_end_is_not_logged(before, end):
    """An interrupted or timed-out child can stream on: the rest of a key has nothing to recognise it by."""
    w = LiveTranscriptWriter("deleg_late_text", 0, "g")
    w.observe("subagent.text", preview=before + "the key is " + _ENV_KEY[:20])
    if end == "complete":
        w.observe("subagent.complete", status="timeout")
    else:
        w.finalize({"status": "interrupted"})
    w.observe("subagent.text", preview=_ENV_KEY[20:] + " late words")
    w.finalize({"status": "interrupted"})
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert ("word word" if before else "the key is") in body
    assert _ENV_KEY[20:] not in body and "late words" not in body


def test_text_streamed_after_a_nested_subagent_ended_is_still_logged():
    """The end of the child's own subagent is relayed through the same callback, with that subagent's id."""
    w = LiveTranscriptWriter("deleg_nested_end", 0, "g")
    w.observe("subagent.complete", status="completed", subagent_id="sa-nested")
    w.observe("subagent.text", preview="later words")
    w.observe("subagent.complete", status="completed")
    assert "later words" in w.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("header", ["PRIVATE KEY-----\n", "PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG v2\n\n",
                                    "RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n\n",
                                    "PRIVATE KEY-----\\r\\n"], ids=["pem", "pgp", "encrypted", "escaped"])
@pytest.mark.parametrize("before", ["", "word " * 798, "word " * 900], ids=["at-the-start", "at-the-cut", "behind-the-cut"])
@pytest.mark.parametrize("end", ["finalize", "tool"])
def test_a_private_key_the_stream_stopped_in_is_not_logged(header, before, end):
    w = LiveTranscriptWriter("deleg_open_key", 0, "g")
    text = before + "here it is: -----BEGIN " + header + "\n".join([_PEM_LINE] * 12) + "\n" + _PEM_LINE[:12]
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    if end == "tool":
        w.observe("tool.started", "terminal", "ls")
    else:
        w.finalize({"status": "interrupted"})
    body = w.path.read_text(encoding="utf-8")
    assert _PEM_LINE[:12] not in body
    assert ("word word" if before else "here it is: [REDACTED PRIVATE KEY]") in body


def test_text_after_a_mentioned_or_finished_private_key_is_kept():
    w = LiveTranscriptWriter("deleg_key_mention", 0, "g")
    w.add_stream_delta("no -----BEGIN " + "PRIVATE KEY----- line was found in agent/subagents/progress/handlers")
    w.flush_stream()
    w.add_stream_delta("key: " + _PEM.replace((_PEM_LINE + "\n") * 18, "") + " and the documentation/reference/pages follow")
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert "line was found in agent/subagents/progress/handlers" in body
    assert "[REDACTED PRIVATE KEY] and the documentation/reference/pages follow" in body


_KEY_BODY = "\n" + "\n".join([_PEM_LINE] * 12) + "\n"
_BEGIN, _END = "-----BEGIN ", "-----END "
_PEM_NAME, _PGP_NAME = "PRIVATE KEY", "PGP PRIVATE KEY BLOCK"


@pytest.mark.parametrize("key", [
    *[_BEGIN + name + "-----" + _KEY_BODY + (_END + name + "-----")[:-cut]
      for name in (_PEM_NAME, "RSA " + _PEM_NAME, _PGP_NAME) for cut in (1, 3, 5, 8)],
    _BEGIN + _PGP_NAME + "-----" + _KEY_BODY + _END + "PGP " + _PEM_NAME + "-----",
    _BEGIN + _PEM_NAME + "-----" + _KEY_BODY + _END + _PEM_NAME + " BLOCK-----",
    _BEGIN + _PEM_NAME + "-----" + _KEY_BODY + _BEGIN + _PGP_NAME + "-----" + _KEY_BODY + _END + _PGP_NAME + "-----",
    _BEGIN + _PGP_NAME + "-----" + _KEY_BODY + _PEM,
    "private_key=" + _BEGIN + _PEM_NAME + "-----" + _KEY_BODY,
    _BEGIN + _PEM_NAME + "-----" + _KEY_BODY * 7,
])
@pytest.mark.parametrize("before", ["", "word " * 900], ids=["at-the-start", "behind-the-cut"])
@pytest.mark.parametrize("after", ["", " word" * 4000], ids=["reply-ends", "reply-goes-on"])
def test_a_private_key_without_its_own_end_line_is_not_logged(key, before, after):
    """An end line counts only when the masking pairs it with that begin line."""
    w = LiveTranscriptWriter("deleg_key_end", 0, "g")
    text = before + "here it is: " + key + after
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    w.finalize({"status": "interrupted"})
    body = w.path.read_text(encoding="utf-8")
    assert _PEM_LINE[:12] not in body
    assert ("here " if after else "here it is: ") in body, "the text in front of the key is shown"


@pytest.mark.parametrize("after", ["", " word" * 4000], ids=["reply-ends", "reply-goes-on"])
def test_a_path_behind_a_mentioned_begin_line_is_kept(after):
    w = LiveTranscriptWriter("deleg_key_path", 0, "g")
    w.add_stream_delta("After `" + _BEGIN + _PEM_NAME + "-----`, documentation/reference/pages explains it." + after)
    w.finalize({"status": "completed"})
    assert "documentation/reference/pages explains it." in w.path.read_text(encoding="utf-8")


def test_a_reply_is_withheld_and_not_kept_when_the_masking_is_unavailable(monkeypatch):
    w = LiveTranscriptWriter("deleg_no_masking", 0, "g")
    monkeypatch.setitem(sys.modules, "agent.redact", None)
    for _ in range(3):
        w.add_stream_delta("plain words " * 1200)
        assert w._stream_len < _WINDOW
    w.finalize({"status": "completed"})
    body = w.path.read_text(encoding="utf-8")
    assert "plain words" not in body
    assert "assistant| [line withheld: redaction unavailable]" in body


@pytest.mark.parametrize("text", [
    _BEGIN + _PEM_NAME + "-----" + _KEY_BODY + "word " * 1700 + _PEM.replace(_PEM_LINE, "\n".join([_PEM_LINE] * 3)),
    "".join(_BEGIN + _PGP_NAME + "-----" + _KEY_BODY * 5 + _END + end + "----- " for end in (_PEM_NAME, _PGP_NAME, _PEM_NAME)),
], ids=["complete", "one-more-without-an-end-line"])
def test_a_private_key_behind_one_without_an_end_line_is_not_logged(text):
    """The first key masks all that follows it, so no cut in front of the second one looks clean."""
    w = LiveTranscriptWriter("deleg_two_keys", 0, "g")
    text += " word" * 3000
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    w.finalize({"status": "completed"})
    body = w.path.read_text(encoding="utf-8")
    assert _PEM_LINE[:12] not in body
    assert "word word" in body


_WINDOW = _STREAM_BUFFER_FLUSH_CHARS + dll.CONTEXT_CHARS
_SK = "sk-" + "proj-" + "aBcD1234eFgH5678" * 3 + "TAILpartOfTheKey"
_URL, _SETTING = "see https://example.com/docs ", "app.password=" + "Hunter2Hunter2 "


@pytest.mark.parametrize(("first", "last", "secret"), [
    (_SETTING, _URL, _SK),
    ("openai_key=" + "Hunter2Hunter2 ", _URL, _SK),
    (_URL, _SETTING, _SK),
    (_BEGIN + _PEM_NAME + "----- ", _END + _PEM_NAME + "----- ", _SK),
    (_URL, _SETTING, "openai_key=" + _SK),
    (_SETTING, "", "https://example.com/" + _SK),
    (_SETTING, _URL, "x-api-key: " + _SK[8:]),
    (_SETTING, _SETTING + "word " * 386, "https://example.com/" + _SK),
], ids=["setting-then-url", "lowercase-key-then-url", "url-then-setting", "key-lines-far-apart", "in-a-setting", "in-a-url",
        "in-a-header", "in-a-url-soon-after-a-setting"])
@pytest.mark.parametrize("inside", [20, 50, 64])
def test_a_streamed_secret_across_the_end_of_the_buffer_is_redacted(first, last, secret, inside):
    """A URL switches the masking of lowercase settings off for the whole text, so masking two sides apart hides
    more than masking them together. That is no reason to cut at the end of the buffer, where nothing was checked."""
    w = LiveTranscriptWriter("deleg_buffer_end", 0, "g")
    room = _WINDOW - len(first) - len(last) - len(secret) + inside
    text = first + ("word " * _WINDOW)[:room - 1] + " " + last + secret + " and that is all " + "word " * 3000
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert "TAILpart" not in body
    assert body.count("| ") > 4


def _cookies(pairs: int) -> str:
    return "Cookie: " + "".join(f"c{i:04d}=Zq7Wx2Er5Ty8Ui1Op4As; " for i in range(pairs)) + "session=TAILpartOfTheCookie"


@pytest.mark.parametrize("text", [
    _cookies(410),
    "send " + _cookies(410),
    _SETTING + "ordinary words " * 470 + _URL + _cookies(200),
], ids=["at-the-start", "in-a-line", "behind-a-setting-and-a-url"])
def test_a_long_streamed_cookie_list_at_the_end_of_the_buffer_is_redacted(text):
    """A cut is checked with the header's name in view, however far in front of the cut that name stands."""
    w = LiveTranscriptWriter("deleg_long_cookie", 0, "g")
    text += " and that is all " + "ordinary words " * 1000
    for i in range(0, len(text), 7):
        w.add_stream_delta(text[i:i + 7])
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert "Zq7Wx" not in body and "TAILpart" not in body
    assert "ordinary words ordinary words" in body


class _WatchedLock:
    """A lock that reports when somebody has to wait for it."""

    def __init__(self, waited: threading.Event):
        self._lock, self._waited = threading.Lock(), waited

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            self._waited.set()
            self._lock.acquire()

    def __exit__(self, *exc):
        self._lock.release()


@pytest.mark.parametrize("other", ["append", "finalize"])
def test_a_flush_that_overlaps_another_thread_keeps_every_word_once(other):
    """An interrupted batch finalizes the log from the parent's thread while the child still streams."""
    w = LiveTranscriptWriter("deleg_stream_race", 0, "g")
    w.observe("subagent.text", preview="early words ")
    write, threads, met = w.assistant_text, [], threading.Event()
    w._stream_lock = _WatchedLock(met)

    def act():
        if other == "append":
            w.observe("subagent.text", preview="late words")
        else:
            w.finalize({"status": "interrupted"})
        met.set()  # nothing held it back

    def overlapped(text):
        if not threads:
            threads.append(threading.Thread(target=act, daemon=True))
            threads[0].start()
            assert met.wait(10), "the other thread must reach the stream before this line is written"
        write(text)

    w.assistant_text = overlapped
    w.flush_stream()
    threads[0].join(10)
    assert not threads[0].is_alive()
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert body.count("early words") == 1
    assert body.count("late words") == (other == "append")


def test_text_after_a_streamed_secret_longer_than_the_cap_is_still_written():
    """No cut in front of the secret is possible, so the line ends behind it."""
    w = LiveTranscriptWriter("deleg_redact_long", 0, "g")
    text = _PEM.replace(_PEM_LINE, "\n".join([_PEM_LINE] * 4)) + "\n" + "word " * 3000
    for i in range(0, len(text), 50):
        w.add_stream_delta(text[i:i + 50])
    w.flush_stream()
    body = w.path.read_text(encoding="utf-8")
    assert _PEM_LINE not in body
    shown = [ln for ln in body.splitlines() if "| word word" in ln]
    assert len(shown) >= len("word " * 3000) // _STREAM_BUFFER_FLUSH_CHARS


def test_a_long_streamed_reply_is_written_in_order_and_before_it_ends():
    w = LiveTranscriptWriter("deleg_stream_long", 0, "g")
    text = "".join(f"n{i:05d} " for i in range(4000))
    for i in range(0, len(text), 9):
        w.add_stream_delta(text[i:i + 9])
        assert w._stream_len < 4 * _STREAM_BUFFER_FLUSH_CHARS, "the buffer must stay bounded"
    assert "n00000" in w.path.read_text(encoding="utf-8"), "a long reply must show up while it streams"
    w.flush_stream()
    lines = [ln.split("| ", 1)[1] for ln in w.path.read_text(encoding="utf-8").splitlines() if "assistant" in ln]
    starts = [text[at:at + 40].strip() for at in range(0, len(text), _STREAM_BUFFER_FLUSH_CHARS)]
    assert len(lines) == len(starts)
    assert all(line.startswith(start) for line, start in zip(lines, starts, strict=True))


def test_benign_transcript_content_is_untouched():
    """Redaction must not mangle ordinary transcript text."""
    w = LiveTranscriptWriter("deleg_redact_benign", 0, "refactor the parser")
    w.observe("tool.started", "read_file", "src/parser.py", None)
    w.observe("tool.completed", "read_file", None, None, result="def parse(x): ...", duration=1.5)
    body = w.path.read_text(encoding="utf-8")
    assert "src/parser.py" in body
    assert "def parse(x)" in body
    assert "refactor the parser" in body
