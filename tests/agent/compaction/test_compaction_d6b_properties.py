"""Zero-mock Hypothesis properties for compressor text boundaries and the turn-loop compaction gates.

Each section builds real production objects (``AIAgent``, ``ContextCompressor``, ``CompressionCommitFence``,
SQLite stores, the kanban dashboard router) and talks to the loopback ``FakeLLMServer`` for every model call.
No ``unittest.mock``, no patched production attributes, no source reading. Slow loopback examples run with
shrinking off so a failure reports its first falsifying example.

Compressor text boundaries (chronology, redaction, config defaults)
-------------------------------------------------------------------

Zero-mock properties for the compressor's text boundaries: chronology labels, strict redaction, config defaults.

Every summarizer call goes through the real auxiliary client to a loopback Chat Completions server
(``tests.fakes.fake_llm_provider.FakeLLMServer``); what the summarizer was asked is read from the recorded
request body, and a failed summary is a real HTTP 422 answer, so the deterministic fallback is the production
one. Redaction runs inside a real routed profile whose ``.env`` opts out of ordinary redaction
(``HERMES_REDACT_SECRETS=false`` bound with ``bind_profile_scope``), so every compaction boundary must stay
strict on its own. Config parsing runs against a real ``AIAgent`` on the loopback; the warn-once state of the
retired ``micro_compact`` key is read, never reset: in-process examples assert relative to the live flag, and
the fresh-process cases run in a real child interpreter.

Properties:

1. Rows the first compaction kept verbatim ahead of its summary reach the next summarizer marked
   ``[OLDER THAN PREVIOUS SUMMARY]`` (unless stamped after the summary, or no user row leads), the first
   newer row is marked ``[NEWER THAN PREVIOUS SUMMARY]``, the precedence rule rides the request exactly when a
   row is marked, the internal marker key never leaks, and the summary quotes exactly the marked user rows
   under ``[SENT BEFORE AN EARLIER SUMMARY]``. A first compaction carries none of it. When the sampler elides
   the transition row, no later row is demoted.
2. With no newer request since the summary, the newer task survives both a model summary and the real
   fallback (and a newer request still wins), and the opening brief stays quoted under its label.
3. Every compaction text boundary (serializer input, tool arguments, summarizer output, iterative seed,
   manual and auto focus, previous-summary re-entry, quotes, anchors, fallback, task snapshot, language
   sample) is strictly redacted while ordinary redaction is off, private-key blocks included.
4. ``_parse_compression_config`` falls back to ``DEFAULT_CONFIG`` per key, keeps an explicit
   ``threshold_tokens: null``, and ignores retired ``micro_compact*`` keys, warning once per process only
   when one is enabled.

Turn-loop compaction gates
--------------------------

Zero-mock properties for the turn-loop compaction gates.

Replaces ``tests/agent/test_post_tool_compression_attempt_cap.py``,
``tests/agent/test_mid_turn_compaction_turn_boundary.py``, ``tests/agent/test_compression_trigger_labels.py`` and
``tests/agent/test_turn_context_compaction.py``.

Every example builds a real ``AIAgent`` against the loopback ``FakeLLMServer`` with a private real SQLite store
(``open_persistence`` in its own ``TemporaryDirectory``) and runs real turns: real ``todo_list`` tool calls, real
pre-API / post-tool / turn-start gates, the real ``AIAgent._compress_context`` lifecycle and its content-free attempt
record (``trigger_source``), read from the real attempt log line it emits. Pressure is real provider usage
(``prompt_tokens_fn``) against the engine's threshold.

The only stand-in sits at the plugin boundary: ``_g2_PressureEngine`` is a real ``ContextEngine`` subclass (the
interface every bound engine implements) whose ``compress`` follows a generated outcome plan (shrink / no-op) so a
test can demand compression on every gate. The native-checkpoint, cooldown-route and disabled-compression
properties run on the agent's own built-in ``ContextCompressor`` and the real summariser path.

Properties:

1. Attempt cap: across a tool loop of N rounds under constant pressure, the loop's compactions (pre-API + post-tool)
   number ``min(N, cap)`` at least and ``cap`` at most, every turn (the budget resets per turn); pre-API and
   post-tool draw on one budget. A native checkpoint captured mid-turn holds the post-tool gate until real usage.
2. Turn boundary: a post-tool compaction re-anchors this turn's user row (``_persist_user_message_idx``); a pre-API
   compaction mid-turn keeps this turn's assistant tool_call and its real tool result on the next wire request.
3. Trigger labels: each automatic caller (idle / turn_start_threshold / engine_preflight / pre_api / post_tool)
   names itself in the attempt record; a moved compression route clears the old summariser's cooldown before the
   pre-API gate reads it, so the same pass compresses.
4. Turn context: the Codex app-server gate owns compaction exactly for ``native``/``off`` (any case); with
   compression disabled, turn-start compaction leaves the transcript untouched, re-arms the overflow warning when
   under the window, and resets the per-turn response/display flags.

"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings, strategies as st
from hypothesis.stateful import precondition

from agent import agent_init as _g1_agent_init
from agent.agent_init import _parse_compression_config
from agent.compaction.assembly import AFTER_SUMMARY_LABEL, BEFORE_SUMMARY_LABEL, OLD_QUOTE_LABEL
from agent.compaction.context_accounting import set_usage_anchor
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor, SUMMARY_PREFIX, _build_anchor_index, _build_verbatim_user_section, _redact_compaction_text
from agent.compaction.summary import BEFORE_SUMMARY_RULE
from agent.compaction.turn.preflight_flow import CompactionOutcome, _codex_native_auto_compaction, run_turn_start_compaction
from agent.context_engine import ContextEngine
from hermes_cli.config import DEFAULT_CONFIG
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, MODEL_ID, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session


# ====================================================================================================
# Section: compressor text boundaries (chronology, redaction, config defaults)
# ====================================================================================================

_G1_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_G1_LOOPBACK = dict(deadline=None, phases=_G1_PHASES,
                    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_G1_PURE = settings(max_examples=12, deadline=None, phases=_G1_PHASES,
                    suppress_health_check=[HealthCheck.function_scoped_fixture])
_G1_KEY = "_before_previous_summary"  # the summarizer-window marker key; must never reach a request or a row
_G1_RULE_TAIL = "it conflicts with the previous summary or a later turn, it loses"
_G1_OLD_QUOTE_NOTE = "loses to any later change recorded above"
_G1_OPENING_NOTE = "Each still applies unless a later change is recorded above"
_G1_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=9)
_G1_WORDS = st.lists(_G1_WORD, min_size=1, max_size=6).map(" ".join)


# -- loopback provider ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def g1_server() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def g1_llm(g1_server: FakeLLMServer, hermes_home: Any) -> Iterator[FakeLLMServer]:
    """The loopback, reset, with the isolated home routing main and auxiliary requests to it."""
    from agent import auxiliary_client

    g1_server.reset()
    hermes_home.point_to_llm(g1_server)
    auxiliary_client.shutdown_cached_clients()
    yield g1_server
    auxiliary_client.shutdown_cached_clients()


def _g1_compressor(srv: FakeLLMServer, mode: str = "lean", **overrides: Any) -> ContextCompressor:
    kwargs: dict[str, Any] = dict(
        model=MODEL_ID, base_url=srv.base_url, api_key="sk-fake-test", provider="custom", quiet_mode=True,
        threshold_percent=0.85, protect_first_n=3, protect_last_n=1, config_context_length=100_000, tail_mode=mode,
    )
    kwargs.update(overrides)
    return ContextCompressor(**kwargs)


def _g1_answer(text: str):
    return lambda _req: Text(text)


def _g1_fail(_req: dict[str, Any]) -> Error:
    return Error(422, "unprocessable summary request")  # a non-terminal failure: the static fallback is used


def _g1_requests(srv: FakeLLMServer) -> list[dict[str, Any]]:
    return [body for body in srv.aux_requests() if "messages" in body]


def _g1_wire(request: dict[str, Any]) -> str:
    """Everything after the system slot: the typed turns (lean) or the one user message (legacy)."""
    return "\n".join(str(m.get("content") or "") for m in request["messages"][1:])


def _g1_summary(rows: list[dict[str, Any]]) -> str:
    [summary] = [m["content"] for m in rows if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    return summary


# -- 1. chronology on the wire and in the quotes ----------------------------------------------------------------


def _g1_tok(i: int) -> str:
    return f"<r{i}>"


@st.composite
def _g1_chronology(draw: st.DrawFn) -> dict[str, Any]:
    """Opening rows (role, stamped before the summary?), whether a summary follows them, then newer rows."""
    n_open = draw(st.integers(min_value=1, max_value=4))
    first = draw(st.sampled_from(["user", "assistant"]))
    roles = [first if i % 2 == 0 else ("assistant" if first == "user" else "user") for i in range(n_open)]
    opening = [(role, draw(st.booleans())) for role in roles]
    post_first = draw(st.sampled_from(["user", "assistant"]))
    return {
        "opening": opening, "summary": draw(st.booleans()), "post": draw(st.integers(min_value=5, max_value=8)),
        "post_first": post_first, "words": draw(_G1_WORDS),
    }


def _g1_chronology_rows(scn: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str], list[bool]]:
    """The transcript, its row roles (summary row excluded) and which rows the compressor must mark older."""
    rows: list[dict[str, Any]] = [{"role": "system", "content": "system prompt"}]
    roles: list[str] = []
    for i, (role, before) in enumerate(scn["opening"]):
        rows.append({"role": role, "content": f"{_g1_tok(i)} {scn['words']} opening {i}",
                     "timestamp": 10.0 if before else 35.0})
        roles.append(role)
    if scn["summary"]:
        rows.append({"role": "assistant", "content": f"{SUMMARY_PREFIX}\n## Constraints\nCorrected by the user: drop it",
                     COMPRESSED_SUMMARY_METADATA_KEY: True, "timestamp": 30.0})
    role = scn["post_first"]
    for j in range(scn["post"]):
        i = len(roles)
        rows.append({"role": role, "content": f"{_g1_tok(i)} {scn['words']} newer {j}", "timestamp": 40.0 + j})
        roles.append(role)
        role = "assistant" if role == "user" else "user"
    if roles[-1] != "user":
        rows.append({"role": "user", "content": "active request", "timestamp": 90.0})
    leads_with_user = any(r == "user" for r, _ in scn["opening"])
    marked = [scn["summary"] and leads_with_user and before for _, before in scn["opening"]]
    return rows, roles, marked + [False] * scn["post"]


_G1_LEGACY_SHAPE = {"opening": [("user", True), ("assistant", True), ("user", True)], "summary": True, "post": 5,
                    "post_first": "user", "words": "keep the endpoint"}


@pytest.mark.parametrize("mode", ["lean", "legacy"])
@settings(max_examples=12, **_G1_LOOPBACK)
@given(scn=_g1_chronology())
@example(scn=_G1_LEGACY_SHAPE)  # opening rows older, first newer row is a user row merged onto the last one
@example(scn={**_G1_LEGACY_SHAPE, "post_first": "assistant"})
@example(scn={**_G1_LEGACY_SHAPE, "opening": [("user", False), ("assistant", False), ("user", False)]})  # stamped after
@example(scn={**_G1_LEGACY_SHAPE, "summary": False})  # first compaction: nothing is older than a summary
@example(scn={**_G1_LEGACY_SHAPE, "opening": [("assistant", True)]})  # no user row leads: tail tool work, unmarked
@example(scn={**_G1_LEGACY_SHAPE, "opening": [("user", True), ("assistant", False), ("user", True)]})
def test_g1_rows_ahead_of_a_previous_summary_carry_their_chronology(g1_llm, mode, scn):
    rows, roles, marked = _g1_chronology_rows(scn)
    g1_llm.reset(aux=_g1_answer("## Goal\nupdated"))
    compressor = _g1_compressor(g1_llm, mode, protect_first_n=len(scn["opening"]))
    out = compressor.compress(rows, force=True)

    [request] = _g1_requests(g1_llm)
    wire = _g1_wire(request)
    n_open = len(scn["opening"])
    if scn["summary"]:
        # The second compaction folds every opening row, and the first newer row with it.
        assert all(_g1_tok(i) in wire for i in range(n_open + 1)), wire
    for i, role in enumerate(roles):
        if _g1_tok(i) not in wire:
            continue
        newer = not marked[i] and i > 0 and marked[i - 1]
        expected = BEFORE_SUMMARY_LABEL if marked[i] else AFTER_SUMMARY_LABEL if newer else None
        for label in (BEFORE_SUMMARY_LABEL, AFTER_SUMMARY_LABEL):
            assert (f"{label} {_g1_tok(i)}" in wire) == (label == expected), (i, label, wire)
    assert (BEFORE_SUMMARY_RULE in request["messages"][-1]["content"]) == any(marked)
    assert (_G1_RULE_TAIL in json.dumps(request)) == any(marked)
    if not any(marked):  # stamped after the summary, no leading user row, or a first compaction
        assert BEFORE_SUMMARY_LABEL not in json.dumps(request)
    assert _G1_KEY not in json.dumps([request, out], default=str)
    summary = _g1_summary(out)
    if not scn["summary"]:
        assert "PREVIOUS SUMMARY]" not in json.dumps([request, out], default=str)
        assert "EARLIER SUMMARY]" not in json.dumps(out, default=str)
    for i, role in enumerate(roles):
        if role == "user" and not marked[i]:
            assert f"{OLD_QUOTE_LABEL}\n> {_g1_tok(i)}" not in summary, i
    marked_users = [i for i, role in enumerate(roles) if role == "user" and marked[i]]
    if mode == "lean":
        for i in marked_users:
            assert f"{OLD_QUOTE_LABEL}\n> {_g1_tok(i)}" in summary, (i, summary)
        assert (_G1_OLD_QUOTE_NOTE in summary) == bool(marked_users)


_G1_FILLER_PAD = 6_000  # each record near the serializer's per-message cap, so the input must be sampled


@pytest.mark.parametrize("n_newer", [40, 60])
@settings(max_examples=3, **_G1_LOOPBACK)
@given(words=_G1_WORDS)
def test_g1_eliding_the_transition_row_never_demotes_a_later_correction(g1_llm, n_newer, words):
    """The real sampler drops the first newer record: no newer row is labelled older, none newer."""
    rows: list[dict[str, Any]] = [{"role": "system", "content": "system prompt"}]
    for i, role in enumerate(["user", "assistant", "user"]):
        rows.append({"role": role, "content": f"{_g1_tok(i)} {words} " + "o" * _G1_FILLER_PAD, "timestamp": 10.0})
    rows.append({"role": "assistant", "content": f"{SUMMARY_PREFIX}\n## Goal\nprevious", "timestamp": 30.0,
                 COMPRESSED_SUMMARY_METADATA_KEY: True})
    for j in range(n_newer):
        role = "user" if j % 2 == 0 else "assistant"
        body = "Cancel release " if role == "user" else ""
        rows.append({"role": role, "content": f"{_g1_tok(3 + j)} {body}" + "p" * _G1_FILLER_PAD, "timestamp": 40.0 + j})
    rows.append({"role": "user", "content": "active request", "timestamp": 200.0})
    g1_llm.reset(aux=_g1_answer("## Goal\nupdated"))
    _g1_compressor(g1_llm, "lean", config_context_length=200_000).compress(rows, force=True)

    [request] = _g1_requests(g1_llm)
    turns = json.dumps(request["messages"][1:-1])
    assert _g1_tok(3) not in turns, "precondition: the sampler elided the transition row"
    assert "Cancel release" in turns and BEFORE_SUMMARY_LABEL in turns
    assert AFTER_SUMMARY_LABEL not in turns
    shown_newer = [i for i in range(4, 3 + n_newer) if _g1_tok(i) in turns]
    assert shown_newer and not [i for i in shown_newer if f"{BEFORE_SUMMARY_LABEL} {_g1_tok(i)}" in turns]
    assert "only to the marked record" in request["messages"][-1]["content"]


_G1_OLD = "Keep the endpoint for two releases"


def _g1_no_newer_request(task: str, opening: str, works: int, snapshot_in_previous: bool) -> list[dict[str, Any]]:
    """Only assistant work since the summary; the summary may record a task newer than the opening rows."""
    snapshot = f"## Historical Task Snapshot\nUser asked: {task}\n\n" if snapshot_in_previous else ""
    rows: list[dict[str, Any]] = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": opening, "timestamp": 10.0},
        {"role": "assistant", "content": "noted", "timestamp": 10.0},
        {"role": "user", "content": "start", "timestamp": 10.0},
        {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n{snapshot}## Constraints\nCorrected by the user: drop it",
         COMPRESSED_SUMMARY_METADATA_KEY: True, "timestamp": 30.0},
    ]
    rows += [{"role": "assistant", "content": f"work {k}", "timestamp": 40.0 + k} for k in range(works)]
    return rows + [{"role": "assistant", "content": "latest", "timestamp": 60.0},
                   {"role": "user", "content": "active request", "timestamp": 61.0}]


@pytest.mark.parametrize("mode", ["lean", "legacy"])
@pytest.mark.parametrize("snapshot_in", ["reply", "previous"])
@settings(max_examples=4, **_G1_LOOPBACK)
@given(task=_G1_WORDS, pad=st.integers(min_value=0, max_value=5_000), works=st.integers(min_value=2, max_value=3))
@example(task="the newer task", pad=5_000, works=2)
def test_g1_a_model_summary_keeps_the_newer_task_and_the_opening_brief(g1_llm, mode, snapshot_in, task, pad, works):
    reply = "## Goal\nupdated"
    if snapshot_in == "reply":
        reply = f"## Historical Task Snapshot\nUser asked: {task}\n\n" + reply
    g1_llm.reset(aux=_g1_answer(reply))
    opening = _G1_OLD + " x" * pad
    rows = _g1_no_newer_request(task, opening, works, snapshot_in_previous=snapshot_in == "previous")
    summary = _g1_summary(_g1_compressor(g1_llm, mode).compress(rows, force=True))

    if snapshot_in == "reply":  # the snapshot is never reset to an opening row
        assert f"User asked: {task}" in summary
    assert f"{OLD_QUOTE_LABEL}\n> {_G1_OLD}" in summary
    if mode == "legacy":
        assert len(summary[summary.index("## User Messages"):]) < 2_000
        assert _G1_OPENING_NOTE in summary


@pytest.mark.parametrize("mode", ["lean", "legacy"])
@settings(max_examples=4, **_G1_LOOPBACK)
@given(task=_G1_WORDS, newer=_G1_WORDS, works=st.integers(min_value=2, max_value=3))
@example(task="the newer task", newer="ship it", works=2)
def test_g1_the_fallback_keeps_the_newer_task_and_a_newer_request_still_wins(g1_llm, mode, task, newer, works):
    g1_llm.reset(aux=_g1_fail)
    compressor = _g1_compressor(g1_llm, mode)
    summary = _g1_summary(compressor.compress(_g1_no_newer_request(task, _G1_OLD, works, True), force=True))

    assert _g1_requests(g1_llm), "the summarizer was really asked"
    assert compressor._last_summary_fallback_used
    snapshot = summary.split("## Historical Task Snapshot\n", 1)[1].split("\n\n## ", 1)[0]
    assert snapshot == f"User asked: {task}"
    assert f"- {OLD_QUOTE_LABEL} USER: start" in summary and "\n- USER: start" not in summary

    rows = _g1_no_newer_request(task, _G1_OLD, 0, True)
    rows[5:5] = [{"role": "user", "content": newer, "timestamp": 40.0},
                 {"role": "assistant", "content": "did it", "timestamp": 41.0},
                 {"role": "user", "content": "more", "timestamp": 42.0}]
    fresh = _g1_compressor(g1_llm, mode)
    newer_summary = _g1_summary(fresh.compress(rows, force=True))
    assert fresh._last_summary_fallback_used
    assert f"User asked: '{newer}'" in newer_summary


# -- 3. strict redaction at every compaction boundary -----------------------------------------------------------


@contextmanager
def _g1_redaction_opted_out(srv: FakeLLMServer) -> Iterator[None]:
    """A real routed profile whose ``.env`` turns ordinary redaction off; derived text must stay strict."""
    from agent.redact import redact_sensitive_text
    from agent.runtime_scope import bind_profile_scope

    with tempfile.TemporaryDirectory(prefix="g1-opted-out-") as tmp:
        home = write_hermes_home(Path(tmp) / "profile", srv.base_url, api_key="sk-fake-test")
        with (home / ".env").open("a", encoding="utf-8") as env:
            env.write("HERMES_REDACT_SECRETS=false\n")
        with bind_profile_scope(home):
            probe = "api key: sk-" + "q" * 30
            assert redact_sensitive_text(probe) == probe, "precondition: ordinary redaction is off in this profile"
            yield


_G1_ALNUM = st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=40, max_size=40)
_G1_OPAQUE = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=6, max_size=16)


@st.composite
def _g1_secret(draw: st.DrawFn, kind: str) -> tuple[str, list[str], list[str]]:
    """(text, substrings that must not survive, substrings the strict form must show)."""
    if kind == "sk":
        value = "sk-proj-" + draw(_G1_ALNUM)
        return value, [value, "sk-proj-"], []
    if kind == "oauth":
        code, token = "opaque-code-" + draw(_G1_OPAQUE), "opaque-token-" + draw(_G1_OPAQUE)
        url = f"https://localhost/callback?code={code}&access_token={token}&state=keep"
        return url, [code, token], ["code=***", "access_token=***", "state=keep"]
    token = ("array-token-" if kind == "array" else "encoded-array-token-") + draw(_G1_OPAQUE)
    key = "access_token[]" if kind == "array" else "access_token%5B%5D"
    return f"https://localhost/callback?{key}={token}", [token], ["access_token", "=***"]


_G1_KINDS = ["sk", "oauth", "array", "encoded-array"]


@st.composite
def _g1_secrets(draw: st.DrawFn, pinned: str) -> tuple[list[str], list[str], list[str]]:
    kinds = [pinned, *draw(st.lists(st.sampled_from([k for k in _G1_KINDS if k != pinned]), max_size=2, unique=True))]
    drawn = [draw(_g1_secret(kind)) for kind in draw(st.permutations(kinds))]
    return [d[0] for d in drawn], [f for d in drawn for f in d[1]], [r for d in drawn for r in d[2]]


def _g1_assert_strict(text: str, forbidden: list[str], required: list[str]) -> None:
    for secret in forbidden:
        assert secret not in text, secret
    for shown in required:
        assert shown in text, shown


@pytest.mark.parametrize("opted_out", [False, True], ids=["redaction-on", "redaction-opted-out"])
@pytest.mark.parametrize("pinned", _G1_KINDS)
@_G1_PURE
@given(data=st.data(), before=_G1_WORDS, after=_G1_WORDS)
def test_g1_the_compaction_redactor_is_strict_whatever_the_profile_says(g1_llm, opted_out, pinned, data, before, after):
    texts, forbidden, required = data.draw(_g1_secrets(pinned))
    with _g1_redaction_opted_out(g1_llm) if opted_out else _g1_nullcontext():
        result = _redact_compaction_text(f"{before} " + " and ".join(texts) + f" {after}")
        assert _redact_compaction_text(None) == ""
    _g1_assert_strict(result, forbidden, required)
    assert before in result and after in result


@contextmanager
def _g1_nullcontext() -> Iterator[None]:
    yield


def _g1_tool_transcript(texts: list[str]) -> list[dict[str, Any]]:
    secrets = " ".join(texts)
    args = json.dumps({"command": f"curl {texts[0]}", "note": secrets})
    return [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": f"token {secrets} please"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": args}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": f"got {secrets}"},
        {"role": "assistant", "content": "done with the fetch"},
        {"role": "user", "content": "next ask"},
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "active request"},
    ]


@pytest.mark.parametrize("mode", ["lean", "legacy"])
@pytest.mark.parametrize("pinned", _G1_KINDS)
@settings(max_examples=2, **_G1_LOOPBACK)
@given(data=st.data(), focus_words=_G1_WORDS)
def test_g1_the_summarizer_request_and_its_echo_are_strict_with_redaction_off(g1_llm, mode, pinned, data, focus_words):
    """Serializer input, tool arguments, tool output and the manual focus reach the wire strictly redacted;
    a summarizer that echoes secrets leaves none in the summary or the iterative seed."""
    texts, forbidden, required = data.draw(_g1_secrets(pinned))
    leaked = "Summary leaked OPENAI_API_KEY " + " and ".join(texts)
    rows = _g1_tool_transcript(texts)
    with _g1_redaction_opted_out(g1_llm):
        g1_llm.reset(aux=_g1_answer(leaked))
        compressor = _g1_compressor(g1_llm, mode, protect_first_n=1)
        serialized = compressor._serialize_for_summary(rows[1:4])
        out = compressor.compress(rows, force=True, focus_topic=f"manual focus {focus_words} " + " ".join(texts))

    _g1_assert_strict(serialized, forbidden, required)
    [request] = _g1_requests(g1_llm)
    wire = json.dumps(request, ensure_ascii=False)
    _g1_assert_strict(wire, forbidden, required)
    assert f"manual focus {focus_words}" in wire
    summary = _g1_summary(out)
    _g1_assert_strict(summary, forbidden, required)
    assert compressor._previous_summary
    _g1_assert_strict(compressor._previous_summary or "", forbidden, required)


@pytest.mark.parametrize("handoff", ["resumed-user-handoff", "assistant-summary-row"])
@pytest.mark.parametrize("pinned", _G1_KINDS)
@settings(max_examples=2, **_G1_LOOPBACK)
@given(data=st.data())
def test_g1_a_leaky_previous_summary_is_redacted_before_it_reenters_the_prompt(g1_llm, handoff, pinned, data):
    texts, forbidden, required = data.draw(_g1_secrets(pinned))
    old_summary = "RESUMED-SUMMARY leaked " + " and ".join(texts)
    head = ({"role": "user", "content": f"{SUMMARY_PREFIX}\n{old_summary}"} if handoff == "resumed-user-handoff"
            else {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n{old_summary}", COMPRESSED_SUMMARY_METADATA_KEY: True})
    rows = [
        {"role": "system", "content": "system prompt"}, head,
        {"role": "assistant", "content": "handoff acknowledged after resume"},
        {"role": "user", "content": "new user turn after resume"},
        {"role": "assistant", "content": "new assistant work after resume"},
        {"role": "user", "content": "more new work after resume"},
        {"role": "assistant", "content": "latest tail response"},
        {"role": "user", "content": "final active request stays in tail"},
    ]
    with _g1_redaction_opted_out(g1_llm):
        g1_llm.reset(aux=_g1_answer("updated summary"))
        compressor = _g1_compressor(g1_llm, "lean", protect_first_n=1)
        compressor.compress(rows, force=True)

    [request] = _g1_requests(g1_llm)
    prompt = "\n".join(str(m.get("content") or "") for m in request["messages"])
    assert "PREVIOUS SUMMARY:" in prompt and "RESUMED-SUMMARY leaked" in prompt
    _g1_assert_strict(prompt, forbidden, required)
    seed = compressor._previous_summary or ""
    assert seed
    for secret in forbidden:
        assert secret not in seed


@pytest.mark.parametrize("pinned", _G1_KINDS)
@settings(max_examples=2, **_G1_LOOPBACK)
@given(data=st.data(), words=_G1_WORDS)
def test_g1_the_real_fallback_summary_and_the_auto_focus_are_strict(g1_llm, pinned, data, words):
    texts, forbidden, required = data.draw(_g1_secrets(pinned))
    secrets = " via ".join(texts)
    rows = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": f"deploy {words} with {secrets}"},
        {"role": "assistant", "content": f"ran curl {secrets}"},
        {"role": "user", "content": "next ask"},
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "active request"},
    ]
    with _g1_redaction_opted_out(g1_llm):
        g1_llm.reset(aux=_g1_fail)
        compressor = _g1_compressor(g1_llm, "lean", protect_first_n=0)
        out = compressor.compress(rows, force=True)
        direct = compressor._build_static_fallback_summary(rows[1:3], reason="test outage")
        focus = ContextCompressor._derive_auto_focus_topic(
            [{"role": "assistant", "content": "older assistant turn"}, {"role": "user", "content": f"focus has {secrets}"}])

    assert compressor._last_summary_fallback_used
    _g1_assert_strict(_g1_summary(out), forbidden, required)
    _g1_assert_strict(direct, forbidden, required)
    assert focus is not None
    _g1_assert_strict(focus, forbidden, required)


_G1_KEY_LINES = [f"{i:02d}" + "Qk9HVVMx" * 7 + "Zm9v" for i in range(90)]  # made up: 90 lines of base64
_G1_PRIVATE = "PRIVATE " + "KEY"  # in two parts, so that no secret scanner takes this file for a key
_G1_PUTTY_HEAD = "PuTTY-User-Key-File-3: ssh-rsa\nEncryption: none\nComment: k\nPublic-Lines: 1\nAAAA\n"
_G1_KEY_SHAPES = {
    "OpenSSH": (f"-----BEGIN OPENSSH {_G1_PRIVATE}-----\n", 50, f"-----END OPENSSH {_G1_PRIVATE}-----"),
    "PGP": (f"-----BEGIN PGP {_G1_PRIVATE} BLOCK-----\n\n", 90, f"-----END PGP {_G1_PRIVATE} BLOCK-----"),
    "PuTTY": (_G1_PUTTY_HEAD + "Private-Lines: 30\n", 30, "Private-MAC: " + "0f" * 32),
}


def _g1_key(shape: str) -> str:
    head, lines, tail = _G1_KEY_SHAPES[shape]
    return head + "\n".join(_G1_KEY_LINES[:lines]) + "\n" + tail


@pytest.mark.parametrize("shape", list(_G1_KEY_SHAPES))
@pytest.mark.parametrize("before", ["", "Some context first. " * 150], ids=["key-first", "key-behind-text"])
@_G1_PURE
@given(after=_G1_WORDS)
def test_g1_a_private_key_in_a_quoted_user_message_is_redacted(g1_llm, shape, before, after):
    """The section cuts a message and prefixes each line with "> ": the key has to go first."""
    with _g1_redaction_opted_out(g1_llm):
        section = _redact_compaction_text(_build_verbatim_user_section(
            [{"role": "user", "content": f"{before}Use this key:\n{_g1_key(shape)}\nThen deploy {after}."}]))
    assert not [line for line in _G1_KEY_LINES if line in section]
    assert "Use this key:" in section and f"Then deploy {after}." in section


@settings(max_examples=3, **_G1_LOOPBACK)
@given(after=_G1_WORDS)
def test_g1_a_long_pasted_key_leaves_no_line_in_the_real_fallback_summary(g1_llm, after):
    turns = [{"role": "user", "content": f"Use this key:\n{_g1_key('PGP')}\nThen deploy {after}."},
             {"role": "assistant", "content": "ok"}]
    rows = [{"role": "system", "content": "system prompt"}, *turns,
            {"role": "user", "content": "next ask"}, {"role": "assistant", "content": "working"},
            {"role": "user", "content": "active request"}]
    with _g1_redaction_opted_out(g1_llm):
        g1_llm.reset(aux=_g1_fail)
        compressor = _g1_compressor(g1_llm, "lean", protect_first_n=0)
        summary = _g1_summary(compressor.compress(rows, force=True))
        direct = compressor._build_static_fallback_summary(turns, reason="test outage")
    assert compressor._last_summary_fallback_used
    for text in (summary, direct):
        assert "## User Messages" in text and f"> Then deploy {after}." in text
        assert not [line for line in _G1_KEY_LINES if line in text]


_G1_FOOTER = "Resolve any relative paths against that directory, then run them with the terminal tool using the absolute path."
_G1_AUTO_LOADED = (
    '[IMPORTANT: The "deploy" skill is auto-loaded. Follow its instructions for this session.]\n\n'
    f"BODY-LINE api_key={'sk-proj-' + 'a' * 40}\n\n{_G1_FOOTER}"
)
_G1_SKILL_TURNS = {
    "skill": (
        '[IMPORTANT: The user has invoked the "deploy" skill, indicating they want you to follow its instructions. '
        "The full skill content is loaded below.]\n\nBODY-LINE\n\n"
        "The user has provided the following instruction alongside the skill invocation: {typed}"
    ),
    "bundle": (
        '[IMPORTANT: The user has invoked the "/deploy /check" skill bundle, loading 2 skills.]\n\n'
        "Skills loaded: deploy, check\nUser instruction: {typed}\n\n[Loaded as part of the bundle]\nBODY-LINE"
    ),
    "auto-load": _G1_AUTO_LOADED + "\n\n{typed}",
}


@pytest.mark.parametrize("scaffold", list(_G1_SKILL_TURNS))
@pytest.mark.parametrize("head", [_G1_PUTTY_HEAD + "Private-Lines: 30\n", f"-----BEGIN OPENSSH {_G1_PRIVATE}-----\n"],
                         ids=["PuTTY", "no-END-line"])
@settings(max_examples=3, deadline=None, phases=_G1_PHASES, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(count=st.integers(min_value=6, max_value=30))
@example(count=6)
@example(count=30)
def test_g1_a_private_key_typed_with_a_skill_reaches_no_part_of_the_summary(g1_llm, scaffold, head, count):
    """A skill turn is reduced to what the user typed; that text keeps its line breaks until the key is redacted."""
    from session_rules.turns import register_auto_load_scaffold

    register_auto_load_scaffold(_G1_AUTO_LOADED)  # as the gateway does: the skill text has to be found unredacted
    typed = "Use this key:\n" + head + "\n".join(_G1_KEY_LINES[:count]) + "\n\nThen deploy."
    turns = [{"role": "user", "content": _G1_SKILL_TURNS[scaffold].replace("{typed}", typed)},
             {"role": "assistant", "content": "ok"}]
    with _g1_redaction_opted_out(g1_llm):
        c = _g1_compressor(g1_llm)
        outputs = {
            "quote": _build_verbatim_user_section(turns),
            "fallback": c._build_static_fallback_summary(turns, reason="test outage"),
            "focus": c._derive_auto_focus_topic(turns),
            "task": c._latest_user_task_snapshot(turns),
            "language": c._user_language_reference(turns),
        }
    texts = {name: text or "" for name, text in outputs.items()}
    for name, text in texts.items():
        assert "Use this key:" in text, name
        assert not [line for line in _G1_KEY_LINES if line[:24] in text], name
        assert "BODY-LINE" not in text, name
    assert "> Then deploy." in texts["quote"] and "Then deploy." in texts["task"]


@_G1_PURE
@given(hosts=st.integers(min_value=1, max_value=400), gap=st.integers(min_value=1, max_value=4))
@example(hosts=400, gap=4)
def test_g1_a_long_request_typed_with_a_skill_is_the_task_not_the_skill_body(g1_llm, hosts, gap):
    """Line breaks count towards the task cap; past it the snapshot still shows the request."""
    typed = "Check these hosts:\n" + ("\n" * gap).join(f"host-{i}" for i in range(hosts))
    snapshot = _g1_compressor(g1_llm)._latest_user_task_snapshot(
        [{"role": "user", "content": _G1_SKILL_TURNS["skill"].replace("{typed}", typed)}]) or ""
    assert "Check these hosts:" in snapshot and "BODY-LINE" not in snapshot


@pytest.mark.parametrize("role", ["user", "assistant", "tool"])
@_G1_PURE
@given(unit=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=6, max_size=12),
       repeat=st.integers(min_value=4, max_value=12), issue=st.integers(min_value=10_000, max_value=99_999))
@example(unit="sEcReT123456", repeat=10, issue=12345)
def test_g1_the_anchor_index_holds_no_part_of_a_long_password(g1_llm, role, unit, repeat, issue):
    """The index cuts URLs and error lines; the message has to be redacted before that."""
    password = "pw" + unit * repeat
    with _g1_redaction_opted_out(g1_llm):
        index = _build_anchor_index([{"role": role, "content": (
            f"clone https://user:{password}@host.example/x for #{issue}\n"
            f"ConnectionError: {'could not fetch ' * 4}https://user:{password}@host.example/x"
        )}])
    assert f"#{issue}" in index and "@host.example/x" in index and "ConnectionError" in index
    assert password[:12] not in index and unit not in index


# -- 4. compression config defaults and the retired micro_compact keys ------------------------------------------

_G1_RETIRED = "compression.micro_compact is deprecated and removed"
_G1_TRUTHY = [True, "true", "yes", "on", 1]
_G1_FALSY = [False, None, "false", "no", 0]


@pytest.fixture
def g1_agent(g1_llm: FakeLLMServer) -> Iterator[Any]:
    from run_agent import AIAgent

    agent = AIAgent(base_url=g1_llm.base_url, api_key="sk-fake-test", provider="custom", model=MODEL_ID,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
    try:
        yield agent
    finally:
        agent.close()


_G1_DEFAULTS = DEFAULT_CONFIG["compression"]


_G1_SECTIONS = st.one_of(st.none(), st.fixed_dictionaries({}, optional={
    "threshold_tokens": st.one_of(st.none(), st.integers(min_value=1, max_value=500_000)),
    "protect_first_n": st.integers(min_value=0, max_value=8),
    "enabled": st.booleans(),
}))
_G1_MICRO = st.one_of(st.none(), st.fixed_dictionaries({
    "micro_compact": st.sampled_from(_G1_TRUTHY + _G1_FALSY),
    "micro_compact_every_n_turns": st.one_of(st.integers(), st.text(max_size=8)),
    "micro_compact_defrag_threshold_tokens": st.integers(min_value=-10, max_value=10_000),
}))


@settings(max_examples=25, deadline=None, phases=_G1_PHASES, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(section=_G1_SECTIONS, micro=_G1_MICRO)
@example(section=None, micro=None)  # a failed config load hands the parser {}
@example(section={"threshold_tokens": None}, micro=None)  # explicit null: the ratio-only opt-out
@example(section=None, micro={"micro_compact": True, "micro_compact_every_n_turns": "not-a-number",
                              "micro_compact_defrag_threshold_tokens": -5})
@example(section=None, micro={"micro_compact": "false", "micro_compact_every_n_turns": 3,
                              "micro_compact_defrag_threshold_tokens": 4000})
def test_g1_absent_keys_fall_back_to_the_shipped_defaults_and_retired_keys_warn_at_most_once(
    g1_agent, caplog, section, micro,
):
    """Per key, an absent value is ``DEFAULT_CONFIG``'s and an explicit ``threshold_tokens: null`` stays None.
    Retired ``micro_compact*`` keys never reach the settings; the process-wide warning fires on the first
    enabled sighting only, relative to the live warn-once state (never reset here)."""
    merged = {**(section or {}), **(micro or {})}
    cfg = {"compression": merged} if section is not None or micro is not None else {}
    warned_before = _g1_agent_init._micro_compact_retired_warned
    seen = len(caplog.records)
    with caplog.at_level(logging.WARNING):
        results = [_parse_compression_config(g1_agent, cfg) for _ in range(2)]
    given_section = section or {}
    for cs in results:
        expected = given_section["threshold_tokens"] if "threshold_tokens" in given_section else _G1_DEFAULTS["threshold_tokens"]
        assert cs.threshold_tokens == expected
        assert cs.threshold == _G1_DEFAULTS["threshold"]
        assert cs.protect_first == given_section.get("protect_first_n", _G1_DEFAULTS["protect_first_n"])
        assert cs.enabled is given_section.get("enabled", True)
        assert cs.prepare_ahead is True
        assert not [name for name in vars(cs) if name.startswith("micro_compact")]
    warnings = [r.getMessage() for r in caplog.records[seen:] if _G1_RETIRED in r.getMessage()]
    enabled = micro is not None and micro["micro_compact"] in _G1_TRUTHY
    assert len(warnings) == (1 if enabled and not warned_before else 0)
    assert _g1_agent_init._micro_compact_retired_warned is (warned_before or enabled)
    assert not [key for key in _G1_DEFAULTS if key.startswith("micro_compact")]


_G1_CHILD = r"""
import json, logging, sys
from pathlib import Path
records = []
class _Capture(logging.Handler):
    def emit(self, record):
        records.append(record.getMessage())
root = logging.getLogger()
root.addHandler(_Capture(level=logging.WARNING))
root.setLevel(logging.WARNING)
from agent import agent_init
from agent.agent_init import _parse_compression_config
from run_agent import AIAgent
RETIRED = "compression.micro_compact is deprecated and removed"
base_url, config_path, disabled_yaml, enabled_yaml = sys.argv[1:5]
def retired():
    return [m for m in records if RETIRED in m]
def build(compression_yaml):
    path = Path(config_path)
    text = path.read_text(encoding="utf-8").split("compression:")[0]
    path.write_text(text + "compression:\n" + compression_yaml, encoding="utf-8")
    agent = AIAgent(base_url=base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
    cc = agent.context_compressor
    return agent, {"prepared": cc.prepared_compaction is not None,
                   "micro_attrs": [name for name in vars(cc) if "micro" in name]}
out = {"fresh": agent_init._micro_compact_retired_warned is False}
agent, out["disabled_file"] = build(disabled_yaml)
try:
    out["after_disabled_file"] = retired()
    for value in (False, None, "false"):
        _parse_compression_config(agent, {"compression": {"micro_compact": value}})
    out["after_disabled_values"] = retired()
    out["flag_after_disabled"] = agent_init._micro_compact_retired_warned
finally:
    agent.close()
agent, out["enabled_file"] = build(enabled_yaml)
try:
    out["after_enabled_file"] = retired()
    legacy = {"compression": {"micro_compact": True, "micro_compact_every_n_turns": "not-a-number",
                              "micro_compact_defrag_threshold_tokens": -5}}
    out["prepare_ahead"] = [_parse_compression_config(agent, legacy).prepare_ahead for _ in range(2)]
    out["after_legacy_parses"] = retired()
finally:
    agent.close()
print("G1-RESULT " + json.dumps(out))
"""

_G1_LEGACY_YAML = ("  micro_compact: {flag}\n  micro_compact_every_n_turns: 3\n"
                   "  micro_compact_defrag_threshold_tokens: 4000\n")


def test_g1_a_fresh_process_warns_once_from_the_first_enabled_micro_compact(g1_llm):
    """A fresh interpreter (fresh warn-once state) builds real agents from a config.yaml that still names
    micro_compact: both load with prepared compaction and no micro state; a disabled key (file or parse) never
    warns, the first enabled one (the file) warns once, and later enabled parses stay silent."""
    repo = Path(__file__).resolve().parents[3]
    with tempfile.TemporaryDirectory(prefix="g1-child-home-") as tmp:
        home = write_hermes_home(Path(tmp) / "home", g1_llm.base_url, api_key="sk-fake-test")
        env = {**os.environ, "HERMES_HOME": str(home), "OPENAI_API_KEY": "sk-fake-test"}
        proc = subprocess.run(
            [sys.executable, "-c", _G1_CHILD, g1_llm.base_url, str(home / "config.yaml"),
             _G1_LEGACY_YAML.format(flag="false"), _G1_LEGACY_YAML.format(flag="true")],
            cwd=repo, env=env, capture_output=True, text=True, timeout=120, check=False)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("G1-RESULT ")]
    assert proc.returncode == 0 and lines, proc.stderr[-4000:]
    out = json.loads(lines[-1].removeprefix("G1-RESULT "))
    assert out["fresh"]
    for built in (out["disabled_file"], out["enabled_file"]):
        assert built == {"prepared": True, "micro_attrs": []}
    assert out["after_disabled_file"] == out["after_disabled_values"] == []
    assert out["flag_after_disabled"] is False
    [warning] = out["after_enabled_file"]
    assert "background prepared compaction is enabled by default" in warning
    assert out["after_legacy_parses"] == [warning]
    assert out["prepare_ahead"] == [True, True]


# ====================================================================================================
# Section: turn-loop compaction gates
# ====================================================================================================

_g2_Row = dict[str, Any]

_g2_SID = "g2-turn-gates"
_g2_ASK = "g2: work through the todo rounds"
# Each example is a real agent + store + loopback turn; a shrink pass would replay dozens of them, so a failure
# reports the first falsifying example unshrunk.
_g2_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_g2_HEALTH = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
_g2_LOOP_TRIGGERS = frozenset({"pre_api", "post_tool"})
_g2_AUTOMATIC_TRIGGERS = frozenset({"idle", "turn_start_threshold", "engine_preflight", "pre_api", "post_tool"})
_g2_HIGH = 150_000  # provider-reported prompt tokens under pressure (engine threshold is far below)
_g2_LOW = 1_000
_g2_SUMMARY_MARK = "[CONTEXT COMPACTION] g2 condensed"
_g2_ATTEMPT_PREFIX = "context compression attempt telemetry: "


# -- loopback provider + isolated home ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def g2_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture()
def g2_home(g2_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLLMServer:
    """Explicit (never autouse): run from a private cwd; the per-example config is written by ``_g2_session``."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return g2_llm


def _g2_config(*, compression: str = "", extra: str = "") -> str:
    return (
        "compression:\n" + compression
        + "tools:\n  tool_search:\n    enabled: \"off\"\n"  # todo_list stays an eager, directly callable tool
        + "auxiliary:\n  title_generation:\n    enabled: false\n"
        + extra
    )


@contextmanager
def _g2_session(srv: FakeLLMServer, *, config: str, engine: ContextEngine | None = None,
                **agent_kwargs: Any) -> Iterator[tuple[Any, Any]]:
    """A real ``AIAgent`` on the loopback with a private real store; ``engine`` binds a plugin engine."""
    write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url, extra_config=config)
    with tempfile.TemporaryDirectory(prefix="g2-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            agent = AIAgent(
                base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                session_id=_g2_SID, persistence=store, **agent_kwargs,
            )
            if engine is not None:
                agent.context_compressor = engine
            yield agent, store
        finally:
            store.close()


class _g2_AttemptSink(logging.Handler):
    """Collects the content-free attempt records ``_compress_context`` logs (a real logging handler)."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message.startswith(_g2_ATTEMPT_PREFIX):
            self.records.append(json.loads(message[len(_g2_ATTEMPT_PREFIX):]))


@contextmanager
def _g2_attempts() -> Iterator[list[dict[str, Any]]]:
    log = logging.getLogger("agent.compaction.conversation_compression")
    sink, level = _g2_AttemptSink(), log.level
    log.setLevel(logging.INFO)
    log.addHandler(sink)
    try:
        yield sink.records
    finally:
        log.removeHandler(sink)
        log.setLevel(level)


def _g2_triggers(records: list[dict[str, Any]]) -> list[str]:
    return [r["trigger_source"] for r in records]


# -- plugin-boundary engine --------------------------------------------------------------------------------------


class _g2_PressureEngine(ContextEngine):
    """A real ``ContextEngine``: pressure is provider usage vs ``threshold_tokens``; ``compress`` plays ``plan``.

    ``shrink`` folds everything before this turn's ask and this turn's completed tool rounds (all but the newest
    call) into one summary row, keeping the ask and its user rows; when that would not shrink the transcript it
    returns the input. With ``trim`` it instead drops only the oldest ``trim`` history rows. ``noop`` returns the
    input unchanged. The plan's last entry repeats once it runs out."""

    def __init__(self, *, threshold: int = 10_000, plan: list[str] | None = None, preflight_wants: bool = False,
                 ask: str = _g2_ASK, trim: int | None = None) -> None:
        self.threshold_tokens = threshold
        self.context_length = 200_000
        self.plan = list(plan or ["shrink"])
        self.preflight_wants = preflight_wants
        self.ask = ask
        self.trim = trim
        self.calls: list[int] = []

    @property
    def name(self) -> str:
        return "g2-pressure"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        tokens = self.last_prompt_tokens if prompt_tokens is None else prompt_tokens
        return tokens >= self.threshold_tokens

    def should_compress_preflight(self, messages: list[_g2_Row]) -> bool:
        return self.preflight_wants

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        outcome = self.plan[min(len(self.calls), len(self.plan) - 1)]
        self.calls.append(len(messages))
        asks = [i for i, m in enumerate(messages) if m.get("role") == "user" and m.get("content") == self.ask]
        if outcome == "noop" or not asks:
            return messages
        u = asks[-1]
        if self.trim is not None and self.trim <= u:  # front trim: the oldest ``trim`` history rows are dropped
            return [dict(m) for m in messages[self.trim:]]
        newest_call = max((i for i, m in enumerate(messages) if m.get("role") == "assistant" and m.get("tool_calls")),
                          default=len(messages))
        start = max(newest_call, u + 1)
        kept = [messages[u], *(m for m in messages[u + 1:start] if m.get("role") == "user"), *messages[start:]]
        if len(kept) + 1 >= len(messages):
            return messages
        return [{"role": "user", "content": _g2_SUMMARY_MARK}, *(dict(m) for m in kept)]


# -- scripted turns ----------------------------------------------------------------------------------------------

_g2_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=10)


def _g2_todo(i: int, salt: str) -> ToolCall:
    # Distinct content per round: each round's real tool output is novel, so the turn's re-read guard never pauses.
    item = f"round {i} {salt} " + " ".join(f"{salt}{i}x{k}" for k in range(16))
    return ToolCall("todo_list", {"todos": [{"id": f"t{i}", "content": item, "status": "pending"}], "merge": True})


def _g2_history(n_pairs: int, words: str, *, stamp: float | None = None, size: int = 60) -> list[_g2_Row]:
    rows: list[_g2_Row] = []
    for i in range(n_pairs):
        for role in ("user", "assistant"):
            row: _g2_Row = {"role": role, "content": f"{role} {i}: " + (words + " ") * max(1, size // (len(words) + 1))}
            if stamp is not None:
                row["timestamp"] = stamp
            rows.append(row)
    return rows


def _g2_pressure_by_round(rounds: int):
    """Usage per main request: HIGH for the ``rounds`` tool-call responses of a turn, LOW for its final answer,
    so the next turn starts unpressured and every turn's loop owns its own compactions."""
    seen = {"main": 0}

    def tokens(body: dict[str, Any]) -> int:
        if not body.get("tools"):
            return 100
        n = seen["main"]
        seen["main"] += 1
        return _g2_HIGH if n % (rounds + 1) < rounds else _g2_LOW

    return tokens


def _g2_turn_script(rounds: int, salt: str, turn: int) -> list[Any]:
    return [_g2_todo(turn * 100 + i, salt) for i in range(rounds)] + [Text(f"done {turn}")]


# -- 1. attempt cap ----------------------------------------------------------------------------------------------

# (cap, tool rounds per turn, engine plan): every post-tool pass shrinks, or the first leaves the rows unchanged so
# the next pre-API gate compacts too (both sites then draw on the turn's budget).
_g2_CAP_CELLS = [
    pytest.param(1, 3, ["shrink"], id="cap1-n3"),
    pytest.param(2, 1, ["shrink"], id="cap2-n1"),
    pytest.param(3, 2, ["shrink"], id="cap3-n2"),
    pytest.param(None, 5, ["shrink"], id="default-cap-n5"),
    pytest.param(2, 4, ["noop", "shrink"], id="cap2-n4-shared"),
    pytest.param(3, 5, ["noop", "shrink"], id="cap3-n5-shared"),
]


@pytest.mark.parametrize(("cap", "rounds", "plan"), _g2_CAP_CELLS)
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(salt=_g2_WORD, history=st.integers(min_value=1, max_value=6))
def test_g2_loop_compactions_share_one_capped_budget_that_resets_every_turn(g2_home, cap, rounds, plan, salt, history):
    srv = g2_home
    srv.reset(script=_g2_turn_script(rounds, salt, 0) + _g2_turn_script(rounds, salt, 1),
              prompt_tokens_fn=_g2_pressure_by_round(rounds))
    engine = _g2_PressureEngine(plan=plan)
    with _g2_attempts() as records, _g2_session(
        srv, config=_g2_config(compression="  enabled: true\n" if cap is None else f"  max_attempts: {cap}\n"),
        engine=engine,
    ) as (agent, _store):
        if cap is None:  # unset: the resolved default
            cap = 3
        assert agent.max_compression_attempts == cap
        transcript = _g2_history(history, salt)
        for turn in range(2):
            before = len(records)
            result = agent.run_conversation(_g2_ASK, conversation_history=transcript)
            assert result["completed"] is True and result["final_response"] == f"done {turn}", turn
            labels = _g2_triggers(records[before:])
            loop = [t for t in labels if t in _g2_LOOP_TRIGGERS]
            # Every compaction is a labelled automatic one, and none happens outside the loop: no turn starts
            # pressured.
            assert labels == loop, (turn, labels)
            # The post-tool gate fires after every pressured round until the budget is spent; pre-API passes draw
            # on the same budget, so the per-turn total never passes the cap (the budget is per turn).
            assert min(rounds, cap) <= len(loop) <= cap, (turn, labels)
            if rounds >= cap:
                assert len(loop) == cap, (turn, labels)
            if plan == ["shrink"] or turn == 1:
                assert loop == ["post_tool"] * min(rounds, cap), (turn, labels)
            else:
                # An unchanged post-tool pass leaves real pressure anchored: the next pre-API gate compacts too.
                assert loop[:2] == ["post_tool", "pre_api"] and "pre_api" not in loop[2:], labels
            transcript = result["messages"]
        assert len(engine.calls) == len(records)
        # Every main request ran: one per tool round and one for each final answer.
        assert len(srv.main_requests()) == 2 * (rounds + 1)


@pytest.mark.parametrize("checkpoint", [False, True], ids=["no-checkpoint", "native-checkpoint"])
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(rounds=st.integers(min_value=1, max_value=3), salt=_g2_WORD, history=st.integers(min_value=4, max_value=8))
def test_g2_post_tool_gate_waits_for_real_usage_after_a_native_checkpoint(g2_home, checkpoint, rounds, salt, history):
    """The built-in compressor under real pressure: a native checkpoint captured while this turn's response is
    handled (after its usage was booked, as ``build_assistant_message`` does) holds every local compaction until
    the provider's next real reading — which the next tool round re-checkpoints — so nothing compacts."""
    srv = g2_home
    srv.reset(script=_g2_turn_script(rounds, salt, 0), prompt_tokens_fn=lambda body: 60_000 if body.get("tools") else 100)
    host: dict[str, Any] = {}

    def capture_checkpoint(*_args: Any) -> None:
        if checkpoint:  # the production capture: arm the latch, drop the now-stale usage anchor
            host["agent"].context_compressor.note_native_compaction_checkpoint()
            set_usage_anchor(host["agent"], None)

    config = _g2_config(compression="  threshold_tokens: 20000\n  protect_last_n: 2\n  prepare_ahead: false\n")
    with _g2_attempts() as records, _g2_session(srv, config=config, tool_start_callback=capture_checkpoint) as (
        agent, _store,
    ):
        host["agent"] = agent
        result = agent.run_conversation(_g2_ASK, conversation_history=_g2_history(history, salt, size=3_000))
    assert result["completed"] is True and result["final_response"] == "done 0"
    if checkpoint:
        assert (records, srv.aux_requests()) == ([], [])
    else:
        assert "post_tool" in _g2_triggers(records)
        assert srv.aux_requests(), "the real summariser was asked for a summary"


# -- 2. turn boundary --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("trim", [None, 2], ids=["summarize-history", "drop-two-rows"])
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(rounds=st.integers(min_value=1, max_value=3), salt=_g2_WORD, history=st.integers(min_value=1, max_value=5))
@example(rounds=3, salt="pinned", history=4)
def test_g2_post_tool_compaction_reanchors_the_active_user_row(g2_home, trim, rounds, salt, history):
    srv = g2_home
    srv.reset(script=_g2_turn_script(rounds, salt, 0), prompt_tokens_fn=_g2_pressure_by_round(rounds))
    steps: list[tuple[int, int]] = []
    host: dict[str, Any] = {}

    def at_step(*_args: Any) -> None:
        # Each iteration opens with the host's step hook, before the request is prepared: the anchor the post-tool
        # gate left (and the next flush uses), next to the request this iteration is about to send.
        steps.append((host["agent"]._persist_user_message_idx, len(srv.main_requests())))

    # ``drop-two-rows``: the pre-compaction index would land on this turn's tool result.
    engine = _g2_PressureEngine(plan=["shrink"], trim=trim)
    with _g2_attempts() as records, _g2_session(
        srv, config=_g2_config(compression="  max_attempts: 5\n"), engine=engine, step_callback=at_step,
    ) as (agent, store):
        host["agent"] = agent
        result = agent.run_conversation(_g2_ASK, conversation_history=_g2_history(history, salt))
        durable = conversation(store, _g2_SID)
    labels = _g2_triggers(records)
    assert labels == ["post_tool"] * rounds, labels
    wire = srv.main_requests()
    assert [n for _idx, n in steps] == list(range(rounds + 1))
    for idx, n in steps:
        sent = wire[n]["messages"]
        assert 0 <= idx and sent[1 + idx]["role"] == "user" and sent[1 + idx]["content"] == _g2_ASK, (n, idx)
    # After the turn the anchor still names this turn's ask in the compacted transcript.
    messages = result["messages"]
    idx = agent._persist_user_message_idx
    assert 0 <= idx < len(messages) and messages[idx]["content"] == _g2_ASK, idx
    # The ask is durable exactly once, as this turn's live user row.
    assert [m["content"] for m in durable if m["role"] == "user"].count(_g2_ASK) == 1


@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(salt=_g2_WORD, history=st.integers(min_value=2, max_value=15), trim=st.sampled_from([2, 4]))
@example(salt="pinned", history=15, trim=2)  # the stale pre-compaction index lands on this turn's tool result
@example(salt="past", history=6, trim=4)  # ... past the end of the shrunk transcript
def test_g2_pre_api_compaction_mid_turn_keeps_this_turns_tool_pair_on_the_wire(g2_home, salt, history, trim):
    srv = g2_home
    # A read of the (empty) task list: a real tool result, and no task-list snapshot appended after compaction.
    srv.reset(script=[ToolCall("todo_list", {}), Text("done 0")], prompt_tokens_fn=_g2_pressure_by_round(1))
    # The post-tool pass leaves the rows unchanged; the next pre-API gate then summarizes the history away.
    # The pre-API pass drops the ``trim`` oldest history rows (whole exchanges), shifting this turn's rows.
    engine = _g2_PressureEngine(plan=["noop", "shrink"], trim=trim)
    with _g2_attempts() as records, _g2_session(srv, config=_g2_config(), engine=engine) as (agent, _store):
        result = agent.run_conversation(_g2_ASK, conversation_history=_g2_history(history, salt))
    assert result["final_response"] == "done 0"
    assert [(r["trigger_source"], r["commit_status"]) for r in records] == [
        ("post_tool", "aborted"), ("pre_api", "committed")]
    first, last = srv.main_requests()
    # Exactly the dropped rows left the wire; the assistant tool_call and its result joined it.
    assert len(last["messages"]) == len(first["messages"]) - trim + 2
    assert last["messages"][1]["content"] == first["messages"][1 + trim]["content"]
    tail = last["messages"][-3:]
    assert [(m["role"], m.get("tool_call_id")) for m in tail[:2]] == [("user", None), ("assistant", None)]
    assert tail[0]["content"] == _g2_ASK
    [call] = tail[1]["tool_calls"]
    assert tail[2]["role"] == "tool" and tail[2]["tool_call_id"] == call["id"]
    assert call["function"]["name"] == "todo_list"
    # The real tool result reached the wire intact, after its ``Wall time`` line.
    [tool_row] = [m for m in result["messages"] if m["role"] == "tool"]
    assert tail[2]["content"].partition("\n")[2] == tool_row["content"] and "todos" in tail[2]["content"]


# -- 3. trigger labels -------------------------------------------------------------------------------------------


def _g2_label_idle(srv: FakeLLMServer, salt: str):
    srv.reset(script=[Text("done 0")], prompt_tokens_fn=lambda _b: _g2_LOW)
    # Every pre-turn row is an hour old; the engine's threshold is out of reach, so only the idle gate fires.
    config = _g2_config(compression="  idle_compact_after_seconds: 60\n")
    return _g2_PressureEngine(threshold=10**9), config, _g2_history(3, salt, stamp=time.time() - 3_600)


def _g2_label_turn_start(srv: FakeLLMServer, salt: str):
    srv.reset(script=[Text("done 0")], prompt_tokens_fn=lambda _b: _g2_LOW)
    return _g2_PressureEngine(threshold=20_000), _g2_config(), _g2_history(8, salt, size=16_000)


def _g2_label_engine_preflight(srv: FakeLLMServer, salt: str):
    srv.reset(script=[Text("done 0")], prompt_tokens_fn=lambda _b: _g2_LOW)
    return _g2_PressureEngine(threshold=10**9, preflight_wants=True), _g2_config(), _g2_history(6, salt)


def _g2_label_pre_api(srv: FakeLLMServer, salt: str):
    srv.reset(script=_g2_turn_script(1, salt, 0), prompt_tokens_fn=_g2_pressure_by_round(1))
    return _g2_PressureEngine(plan=["noop", "shrink"]), _g2_config(), _g2_history(3, salt)


def _g2_label_post_tool(srv: FakeLLMServer, salt: str):
    srv.reset(script=_g2_turn_script(1, salt, 0), prompt_tokens_fn=_g2_pressure_by_round(1))
    return _g2_PressureEngine(plan=["shrink"]), _g2_config(), _g2_history(3, salt)


_g2_LABEL_CELLS = [
    pytest.param(_g2_label_idle, "idle", id="idle"),
    pytest.param(_g2_label_turn_start, "turn_start_threshold", id="turn_start_threshold"),
    pytest.param(_g2_label_engine_preflight, "engine_preflight", id="engine_preflight"),
    pytest.param(_g2_label_pre_api, "pre_api", id="pre_api"),
    pytest.param(_g2_label_post_tool, "post_tool", id="post_tool"),
]


@pytest.mark.parametrize(("scenario", "label"), _g2_LABEL_CELLS)
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(salt=_g2_WORD)
def test_g2_each_automatic_caller_names_itself_in_the_attempt_record(g2_home, scenario, label, salt):
    srv = g2_home
    engine, config, history = scenario(srv, salt)
    with _g2_attempts() as records, _g2_session(srv, config=config, engine=engine) as (agent, _store):
        result = agent.run_conversation(_g2_ASK, conversation_history=history)
    assert result["completed"] is True
    labels = _g2_triggers(records)
    assert label in labels, labels
    # Every attempt names its caller: none falls back to the unlabelled ``auto``/``unknown``.
    assert set(labels) <= _g2_AUTOMATIC_TRIGGERS, labels
    first = {"idle": "idle", "turn_start_threshold": "turn_start_threshold", "engine_preflight": "engine_preflight",
             "pre_api": "post_tool", "post_tool": "post_tool"}[label]
    assert labels[0] == first, labels
    assert len(engine.calls) == len(records)


@pytest.mark.parametrize("route_moves", [True, False], ids=["route-moved", "route-unchanged"])
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(salt=_g2_WORD, remaining=st.floats(min_value=120.0, max_value=3_000.0))
def test_g2_a_moved_route_clears_the_cooldown_before_the_pre_api_gate_reads_it(g2_home, route_moves, salt, remaining):
    """Built-in compressor with a live summary-failure cooldown: when the compression route moved since the last
    feasibility probe, the pre-API gate re-probes first (clearing the old summariser's cooldown) and compresses in
    the same pass; on an unchanged route the cooldown holds the whole turn."""
    srv = g2_home
    srv.reset(script=[_g2_todo(0, salt), Text("done 0"), _g2_todo(1, salt), Text("done 1")],
              prompt_tokens_fn=lambda body: 90_000 if body.get("tools") else 100)
    compression = "  threshold_tokens: 20000\n  protect_last_n: 2\n  prepare_ahead: false\n"
    config = _g2_config(compression=compression)
    with _g2_attempts() as records, _g2_session(srv, config=config) as (agent, _store):
        history = _g2_history(6, salt, size=3_000)
        first = agent.run_conversation(_g2_ASK, conversation_history=history)
        assert first["completed"] is True and agent._compression_feasibility_checked is True
        # A summary failure on the probed route armed the cooldown (the compressor's own recorder).
        agent.context_compressor._record_compression_failure_cooldown(remaining, "summary model rate-limited")
        assert agent.context_compressor.get_active_compression_failure_cooldown()
        if route_moves:  # side tasks follow config.yaml: the compression task now names another model
            write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url, extra_config=_g2_config(
                compression=compression, extra="  compression:\n    model: fake-model-summary\n"))
        before, main_before = len(records), len(srv.main_requests())
        aux_before = len(srv.aux_requests())
        second = agent.run_conversation(_g2_ASK + " again", conversation_history=first["messages"])
        assert second["completed"] is True
    labels = _g2_triggers(records[before:])
    if route_moves:
        assert labels[:1] == ["pre_api"], labels
        assert agent.context_compressor.get_active_compression_failure_cooldown() is None
        assert len(srv.aux_requests()) > aux_before
    else:
        assert labels == [], labels
        assert agent.context_compressor.get_active_compression_failure_cooldown()
    assert len(srv.main_requests()) - main_before == 2


# -- 4. turn context ---------------------------------------------------------------------------------------------

_g2_API_MODES = ["codex_app_server", "chat_completions", "codex_responses", "anthropic_messages"]
_g2_AUTO_MODES = ["native", "off", "hermes", "OFF", "Native", "HERMES", " off ", "bogus", ""]
# Every (api mode, mode) cell the gate distinguishes, pinned ahead of the generated ones.
_g2_GATE_PINNED = [("codex_app_server", "native"), ("codex_app_server", "OFF"), ("codex_app_server", "off"),
                   ("codex_app_server", "hermes"), ("codex_app_server", "bogus"), ("chat_completions", "native"),
                   ("chat_completions", "hermes")]


def _g2_owned(api_mode: str, auto: str) -> bool:
    mode = auto.strip().lower() or "native"
    return api_mode == "codex_app_server" and (mode if mode in {"native", "off", "hermes"} else "native") != "hermes"


@pytest.mark.parametrize("configured", ["native", "off", "hermes"])
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(cells=st.lists(st.tuples(st.sampled_from(_g2_API_MODES), st.sampled_from(_g2_AUTO_MODES)), max_size=6),
       salt=_g2_WORD)
def test_g2_codex_app_server_owns_compaction_exactly_in_native_and_off_modes(g2_home, configured, cells, salt):
    srv = g2_home
    srv.reset()
    engine = _g2_PressureEngine(threshold=20_000)
    config = _g2_config(compression=f"  codex_app_server_auto: \"{configured}\"\n")  # quoted: bare off is YAML false
    with _g2_attempts() as records, _g2_session(srv, config=config, engine=engine) as (agent, store):
        seed_session(store, _g2_SID, "cli")
        # The configured mode as ``agent_init`` installed it from config.yaml, then each cell's mode set live.
        assert agent.codex_app_server_auto_compaction == configured
        for k, (api_mode, auto) in enumerate([("codex_app_server", configured), *_g2_GATE_PINNED, *cells]):
            if k:
                agent.codex_app_server_auto_compaction = auto
            agent.api_mode = api_mode
            owned = _g2_owned(api_mode, auto)
            assert _codex_native_auto_compaction(agent) is owned, (api_mode, auto)
            # The turn-start pass under real pressure: Hermes starts a compaction only on a route it owns.
            history = _g2_history(8, salt, size=16_000)
            msgs = [*history, {"role": "user", "content": _g2_ASK}]
            before, calls = len(records), len(engine.calls)
            out = run_turn_start_compaction(
                agent, messages=msgs, system_message=None, active_system_prompt="sys", conversation_history=history,
                current_turn_user_idx=len(msgs) - 1, user_message=_g2_ASK, effective_task_id="g2-task",
            )
            new = records[before:]
            assert out.compressed is (not owned), (api_mode, auto)
            if owned:  # the Codex agent compacts its own thread: Hermes starts nothing
                assert (new, len(engine.calls) - calls, out.messages is msgs) == ([], 0, True), (api_mode, auto)
            elif api_mode == "codex_app_server":  # ``hermes``: Hermes asks the (here absent) thread to compact
                assert [(r["trigger_source"], r["route"]) for r in new][:1] == [
                    ("turn_start_threshold", "codex_app_server")], new
            else:  # Hermes' own summary pass ran
                assert _g2_triggers(new)[:1] == ["turn_start_threshold"] and len(engine.calls) > calls, new


@pytest.mark.parametrize("over_window", [False, True], ids=["under-window", "over-window"])
@settings(max_examples=1, deadline=None, phases=_g2_PHASES, suppress_health_check=_g2_HEALTH)
@given(turns=st.lists(st.tuples(st.integers(0, 12), st.integers(1, 10**6)), min_size=1, max_size=4), salt=_g2_WORD)
def test_g2_disabled_compression_leaves_the_turn_start_untouched(g2_home, over_window, turns, salt):
    srv = g2_home
    srv.reset()
    statuses: list[tuple] = []
    config = _g2_config(compression="  enabled: false\n")
    with _g2_attempts() as records, _g2_session(
        srv, config=config, status_callback=lambda *a, **_k: statuses.append(a),
    ) as (agent, _store):
        assert agent.compression_enabled is False
        window = agent.context_compressor.context_length
        for history, snapshot in [(0, 7), *turns]:
            rows = _g2_history(history, salt)
            if over_window:  # raw text far past the window: the real estimate says it does not fit
                rows.append({"role": "assistant", "content": salt * (window * 5 // len(salt) + 1)})
            msgs = [*rows, {"role": "user", "content": _g2_ASK}]
            before = [dict(m) for m in msgs]
            # A blocked-overflow warning already fired this session (deduped on its kind)...
            agent._warn_context_overflow_blocked("cooldown:30", window + 1, window // 2)
            armed = agent._last_ctx_overflow_warn
            assert armed is not None
            # ... and the previous turn left its response/display flags set.
            agent._turn_received_provider_response = True
            agent._turn_preflight_display_snapshot = snapshot
            out = run_turn_start_compaction(
                agent, messages=msgs, system_message=None, active_system_prompt="sys", conversation_history=rows,
                current_turn_user_idx=len(msgs) - 1, user_message=_g2_ASK, effective_task_id="g2-task",
            )
            assert isinstance(out, CompactionOutcome)
            assert out.messages is msgs and msgs == before
            assert out.current_turn_user_idx == len(msgs) - 1 and out.conversation_history is rows
            assert (out.compressed, out.blocked) == (False, False)
            assert agent._turn_received_provider_response is False
            assert agent._turn_preflight_display_snapshot is None
            assert records == [] and srv.requests == []
            if over_window:
                assert agent._last_ctx_overflow_warn == armed  # still over the window: the dedup stays armed
            else:
                # Back under the window: the dedup is re-armed, so the next blocked turn warns again.
                assert agent._last_ctx_overflow_warn is None
                warned = len(statuses)
                agent._warn_context_overflow_blocked("cooldown:30", window + 1, window // 2)
                assert len(statuses) > warned
