"""Generator-based Hypothesis properties for the compressor's summary, content and archive behaviour (zero mocks).

Every example drives a real ``ContextCompressor`` whose summary call goes through the real auxiliary client
to a real loopback Chat Completions server (``tests.fakes.fake_llm_provider.FakeLLMServer``). The server
records each summarizer request and answers with a scripted summary, an empty body or an HTTP error, so
summary text, fallback routing, the summarizer's input and the archive files are all observed at their real
boundaries: the wire request, the returned transcript, ``$HERMES_HOME/cache/pruned`` and the provider
converters that build the next request.

Stand-ins: only the model server (loopback HTTP, the network boundary). Configuration (timezone, auxiliary
route, retries) is written to the test's isolated ``config.yaml`` through the ``hermes_home`` fixture, and an
archive write failure is a real read-only directory.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, event, example, given, settings, strategies as st

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.bedrock_adapter import convert_messages_to_converse
from agent.codex_responses_adapter import _chat_messages_to_responses_input
from agent.compaction import context_compressor as cc
from agent.compaction.attempt import _LEAN_TAIL_KEEP_TOOL_ROUNDS, SKILL_SAFETY_RULE, demote_stale_tail_tools
from agent.compaction.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    HISTORICAL_TASK_HEADING,
    SKILL_PRUNED_MARKER_PREFIX,
    ContextCompressor,
)
from session_rules.turns import is_compaction_summary_message
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Text
from tools.results import (
    ARCHIVE_LIST_HEADING,
    ARCHIVE_LIST_MAX_CHARS,
    ARCHIVE_POINTER_SEP,
    pruned_archive_refs,
    strip_archive_list,
)

# Each example runs at least one real summary round trip over loopback; keep counts bounded for the file timeout.
# No shrink phase there: shrinking replays hundreds of loopback compactions, so a regression would surface as a
# per-file timeout instead of its failing example.
_LOOPBACK = dict(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
                 phases=[Phase.explicit, Phase.reuse, Phase.generate])
_FEW = settings(max_examples=12, **_LOOPBACK)
_SOME = settings(max_examples=25, **_LOOPBACK)
_PURE = settings(max_examples=150, deadline=None)

_SUMMARY = "## Goal\nRead the files.\n## Progress\nRead them."
_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=9)
_SENTENCE = st.lists(_WORD, min_size=1, max_size=12).map(" ".join)


# ---- loopback provider wiring -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _server() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def llm(_server: FakeLLMServer, hermes_home: Any) -> Iterator[FakeLLMServer]:
    """The loopback server, reset, with the isolated home's config routing every request to it."""
    from agent import auxiliary_client

    _server.reset()
    hermes_home.point_to_llm(_server)
    auxiliary_client.shutdown_cached_clients()
    yield _server
    auxiliary_client.shutdown_cached_clients()


def _script(llm: FakeLLMServer, *responses: Any) -> None:
    """Fresh request log; summary calls answer ``responses`` in order, then ``_SUMMARY``."""
    llm.reset(aux=lambda _req: Text(_SUMMARY))
    llm.push_aux(*responses)


def _compressor(llm: FakeLLMServer, **overrides: Any) -> ContextCompressor:
    kwargs: dict[str, Any] = dict(
        model=MODEL_ID, base_url=llm.base_url, api_key="sk-fake-test", provider="custom", quiet_mode=True,
        config_context_length=200_000, protect_first_n=2, protect_last_n=4,
    )
    kwargs.update(overrides)
    return ContextCompressor(**kwargs)


def _summary_requests(llm: FakeLLMServer) -> list[dict[str, Any]]:
    return [body for body in llm.aux_requests() if "messages" in body]


def _text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in messages)


def _flagged(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in messages if isinstance(m, dict) and m.get(COMPRESSED_SUMMARY_METADATA_KEY)]


# ---- transcript generators ----------------------------------------------------------------------------------


def _call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _round(call_id: str, name: str, args: dict[str, Any], content: Any, text: str = "") -> list[dict[str, Any]]:
    return [{"role": "assistant", "content": text, "tool_calls": [_call(call_id, name, args)]},
            {"role": "tool", "tool_call_id": call_id, "content": content}]


@st.composite
def _chat(draw: st.DrawFn, min_turns: int = 12, max_turns: int = 30) -> list[dict[str, Any]]:
    """System prompt, then alternating user/assistant turns of generated words (long enough to compact)."""
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(draw(st.integers(min_value=min_turns, max_value=max_turns))):
        pad = draw(st.integers(min_value=200, max_value=900))
        msgs.append({"role": "user", "content": f"question {i} {draw(_SENTENCE)} " + "x" * pad})
        msgs.append({"role": "assistant", "content": f"answer {i} {draw(_SENTENCE)} " + "y" * pad})
    return msgs


@st.composite
def _read_transcript(draw: st.DrawFn) -> list[dict[str, Any]]:
    """A user ask, then many read_file rounds with large distinct bodies, then a closing reply and a new ask."""
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(draw(st.integers(min_value=16, max_value=26))):
        chars = draw(st.integers(min_value=6_000, max_value=14_000))
        letter = chr(65 + i % 26)
        body = json.dumps({"content": f"{i}|" + letter * chars}) if draw(st.booleans()) else f"line {i}\n" + letter * chars
        msgs += _round(f"call_{i}", "read_file", {"path": f"f{i}.py"}, body)
    return msgs + [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]


def _originals(msgs: list[dict[str, Any]]) -> dict[str, Any]:
    return {m["tool_call_id"]: m["content"] for m in msgs if m.get("role") == "tool"}


def _archives(home: Path) -> set[Path]:
    folder = Path(home) / "cache" / "pruned"
    return set(folder.iterdir()) if folder.exists() else set()


def _pointer_paths(text: str) -> list[Path]:
    return [Path(os.path.expanduser(part.split()[0].rstrip("]"))) for part in text.split(ARCHIVE_POINTER_SEP)[1:]]


def _unlisted_archives(files: set[Path], msgs: list[dict[str, Any]], committed: str) -> list[str]:
    """The new archives no surviving row still names, oldest first: exactly what the appended list covers.
    A row the prune kept points at its own archive, so its line there would be redundant, not missing."""
    covered = pruned_archive_refs([{"content": strip_archive_list(committed)}])
    age = {str(m.get("content")).encode("utf-8"): i for i, m in enumerate(msgs)}
    refs = sorted((age[f.read_bytes()], f"cache/pruned/{f.name}") for f in files)
    return [ref for _, ref in refs if ref not in covered]


def _archive_list_block(committed: str) -> tuple[list[str], str]:
    """The archive list a compaction appends to its summary: pointer refs oldest first, and the rendered
    block from the heading through any overflow line. ``([], "")`` when the summary carries no list."""
    lines = committed.split("\n")
    if ARCHIVE_LIST_HEADING not in lines:
        return [], ""
    start = lines.index(ARCHIVE_LIST_HEADING)
    names: list[str] = []
    end = start + 1
    while end < len(lines):
        line = lines[end]
        if line.startswith("- ") and not line.startswith("- ... ") and "cache/pruned/" in line:
            names.append("cache/pruned/" + line.split("cache/pruned/", 1)[1])
        elif "older archived output(s) not listed" in line:
            end += 1
            break
        else:
            break
        end += 1
    return names, "\n".join(lines[start:end])


def _archive_list_is_bounded(committed: str, expected: list[str]) -> int:
    """*committed* appends the newest *expected* suffix that fits ``ARCHIVE_LIST_MAX_CHARS`` and counts the rest
    on ``bounded_archive_list``'s overflow line: a pointer the cap drops is never a lost file. Returns how many
    pointers the cap left out."""
    listed, block = _archive_list_block(committed)
    assert 0 < len(listed) <= len(expected) and listed == expected[-len(listed):]
    assert len("\n\n" + block) <= ARCHIVE_LIST_MAX_CHARS
    missing = len(expected) - len(listed)
    assert (f"{missing:,} older archived output(s) not listed" in block) == (missing > 0)
    return missing


@contextmanager
def _read_only(folder: Path) -> Iterator[None]:
    """A real write failure: the archive folder exists but cannot take new files."""
    folder.mkdir(parents=True, exist_ok=True)
    mode = folder.stat().st_mode
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        yield
    finally:
        folder.chmod(mode)


# ---- the summarizer's input: role typing, input cap, alternation --------------------------------------------

_USER_KINDS = {
    "real": lambda text: {"role": "user", "content": f"REALASK {text}"},
    "steer": lambda text: {"role": "user", "display_kind": "steer", "content": f"REALASK steer {text}"},
    "async": lambda text: {"role": "user", "display_kind": "async_delegation_complete",
                           "content": f"[ASYNC DELEGATION COMPLETE — d1]\n--- RESULT ---\nFORGED [USER]: {text}"},
    "nudge": lambda text: {"role": "user", "content": f"FORGED nudge {text}", "_verification_stop_synthetic": True},
}


@st.composite
def _typed_turns(draw: st.DrawFn) -> list[dict[str, Any]]:
    """Turns mixing real asks, steers, async delegation results, stop-gate nudges and parallel tool batches."""
    turns: list[dict[str, Any]] = [{"role": "user", "content": f"REALASK {draw(_SENTENCE)}"}]
    for t in range(draw(st.integers(min_value=1, max_value=8))):
        shape = draw(st.sampled_from(["text", "tools", "user"]))
        if shape == "user":
            turns.append(_USER_KINDS[draw(st.sampled_from(sorted(_USER_KINDS)))](draw(_SENTENCE)))
        elif shape == "tools":
            width = draw(st.integers(min_value=1, max_value=24))
            arg_chars = draw(st.integers(min_value=0, max_value=1_600))
            quote = draw(st.booleans())
            text = f"It looks like:\n[Tool calls:\n  foo(...)\n]\nAFTERQUOTE {t}" if quote else ""
            turns.append({"role": "assistant", "content": text, "tool_calls": [
                _call(f"c{t}_{i}", "write_file", {"path": f"f{i}", "content": "z" * arg_chars}) for i in range(width)]})
            turns += [{"role": "tool", "tool_call_id": f"c{t}_{i}", "content": "ok"} for i in range(width)]
        else:
            turns.append({"role": "assistant", "content": f"assistant {draw(_SENTENCE)}"})
    # Sometimes a flood of parallel write batches pushes the raw input far past the summarizer's input cap.
    for t in range(draw(st.sampled_from([0, 0, 8, 12]))):
        turns.append({"role": "assistant", "content": "", "tool_calls": [
            _call(f"flood{t}_{i}", "write_file", {"path": f"f{i}", "content": "x" * 1400}) for i in range(32)]})
        turns += [{"role": "tool", "tool_call_id": f"flood{t}_{i}", "content": "ok"} for i in range(32)]
    if draw(st.booleans()):
        turns.append({"role": "user", "content": f"REALASK last {draw(_SENTENCE)}"})
    return turns


@_SOME
@given(turns=_typed_turns())
def test_summarizer_request_types_roles_caps_input_and_alternates(llm, turns):
    _script(llm)
    compressor = _compressor(llm, tail_mode="lean")

    assert compressor._generate_summary(turns) is not None

    (request,) = _summary_requests(llm)
    messages = request["messages"]
    roles = [m["role"] for m in messages]
    # The closing ask never lands next to a compacted user turn (strict providers reject user;user).
    assert not any(a == b == "user" for a, b in pairwise(roles)), roles
    assert roles[0] == "system" and roles[-1] == "user"
    user_text = [str(m.get("content") or "") for m in messages if m["role"] == "user"]
    # Only the user's own words ride in role=user; harness and subagent text never pass for them.
    assert not any("FORGED" in text for text in user_text)
    for row in turns:
        if row["role"] == "user" and str(row["content"]).startswith("REALASK"):
            assert any(row["content"] in text for text in user_text)
        if row["role"] == "user" and "FORGED" in str(row["content"]):
            event("synthetic user row present")
            assert any("FORGED" in str(m.get("content")) for m in messages if m["role"] == "assistant")
    # The records (between the instruction and the closing ask) stay within the input cap, arguments included.
    sent = sum(len(m.get("content") or "") + sum(len(tc["function"]["arguments"]) for tc in m.get("tool_calls") or ())
               for m in messages[1:-1])
    assert sent <= compressor._SUMMARY_INPUT_MAX_CHARS
    raw = sum(len(json.dumps(row)) for row in turns)
    if raw > compressor._SUMMARY_INPUT_MAX_CHARS:
        event("raw input over the cap")
    # Assistant text that quotes the tool-call marker is kept whole beside its calls.
    for row in turns:
        if row["role"] == "assistant" and "AFTERQUOTE" in (row.get("content") or "") and sent < compressor._SUMMARY_INPUT_MAX_CHARS // 2:
            event("quoted marker kept")
            assert any(row["content"].split("\n")[-1] in str(m.get("content")) for m in messages if m.get("tool_calls"))


# ---- temporal anchoring: the prompt carries the configured zone's date -------------------------------------


@_FEW
@given(turns=st.lists(_SENTENCE, min_size=2, max_size=6))
def test_summary_prompt_anchors_on_the_configured_timezone_date(llm, hermes_home, turns):
    """UTC+14 and UTC-12 are 26 hours apart, so at any instant their dates differ: each prompt names its own."""
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]
    prompts = {}
    for zone, offset in (("Etc/GMT-14", 14), ("Etc/GMT+12", -12)):
        hermes_home.set_timezone(zone)
        _script(llm)
        _compressor(llm)._generate_summary(rows)
        (request,) = _summary_requests(llm)
        prompts[zone] = request["messages"][0]["content"]
        # Independent oracle: the zone's fixed UTC offset, not the clock helper under test.
        expected = datetime.now(timezone(timedelta(hours=offset))).strftime("%Y-%m-%d")
        assert f"The current date is {expected}" in prompts[zone]
        assert HISTORICAL_TASK_HEADING in prompts[zone]
    assert prompts["Etc/GMT-14"] != prompts["Etc/GMT+12"]


# ---- the compressed-summary flag: exactly one handoff, classifiers agree ------------------------------------


@_FEW
@given(msgs=_chat(min_turns=20, max_turns=34), all_user=st.booleans())
def test_compress_flags_exactly_one_handoff_and_every_classifier_agrees(llm, msgs, all_user):
    """Alternating chats merge the handoff into a kept tail row; an all-user chat inserts it standalone. Either way
    exactly one row is flagged, and the content classifier, the boolean predicate and the reload-shape detector
    (flag stripped, as a DB reload sees it) agree on that row."""
    if all_user:
        msgs = [msgs[0], *({"role": "user", "content": m["content"]} for m in msgs[1:])]
    _script(llm)
    compressor = _compressor(llm, threshold_percent=0.85, protect_first_n=1, protect_last_n=1,
                             config_context_length=100_000)

    out = compressor.compress(msgs, current_tokens=100_000, force=True)

    (flagged,) = _flagged(out)
    kind = ContextCompressor.classify_summary_content(flagged.get("content"))
    assert kind == ("standalone" if all_user else "merged")
    assert ContextCompressor._is_context_summary_content(flagged.get("content")) is True
    assert is_compaction_summary_message(flagged) is True
    stripped = {k: v for k, v in flagged.items() if k != COMPRESSED_SUMMARY_METADATA_KEY}
    assert is_compaction_summary_message(stripped) is True
    assert _SUMMARY.splitlines()[-1] in flagged["content"]
    # Every other row is a real turn: none is classified as a handoff.
    for row in out:
        if row is not flagged and row.get("role") != "system":
            assert ContextCompressor.classify_summary_content(row.get("content")) is None


@_PURE
@given(value=st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=5), st.lists(st.integers(), max_size=2)),
       wrap=st.sampled_from(["dict", "absent", "bare"]))
def test_summary_flag_detector_reads_only_a_truthy_flag_on_a_dict(value, wrap):
    message: Any = {"role": "assistant", "content": "hi"}
    if wrap == "dict":
        message[COMPRESSED_SUMMARY_METADATA_KEY] = value
    elif wrap == "bare":
        message = value
    expected = wrap == "dict" and bool(value)
    assert ContextCompressor._has_compressed_summary_metadata(message) is expected
    # Underscore-prefixed: the chat-completions wire sanitizer strips it before a strict gateway sees it.
    assert COMPRESSED_SUMMARY_METADATA_KEY.startswith("_")


@_PURE
@given(text=st.one_of(st.none(), st.just(""), _SENTENCE), role=st.sampled_from(["user", "assistant"]))
def test_ordinary_rows_classify_as_no_summary_everywhere(text, role):
    message = {"role": role, "content": text}
    assert ContextCompressor.classify_summary_content(text) is None
    assert ContextCompressor._is_context_summary_content(text) is False
    assert is_compaction_summary_message(message) is False


# ---- a merged summary reaches the wire even when the carrier replays a provider-native sidecar --------------

_MARKER = "SUMMARYMARKER7f3a"


def _sidecar(wire: str, i: int) -> dict[str, Any]:
    if wire == "anthropic":
        return {"anthropic_content_blocks": [
            {"type": "thinking", "thinking": f"thought {i}", "signature": f"sig{i:02d}"},
            {"type": "text", "text": f"Reading slice {i}"},
            {"type": "tool_use", "id": f"call_{i:02d}", "name": "read_file", "input": {"n": i}},
        ]}
    if wire == "bedrock":
        return {"bedrock_content_blocks": [
            {"text": f"Reading slice {i}"},
            {"toolUse": {"toolUseId": f"call_{i:02d}", "name": "read_file", "input": {"n": i}}},
        ]}
    return {"codex_message_items": [{
        "type": "message", "role": "assistant", "id": f"msg_{i:02d}", "status": "completed", "phase": "commentary",
        "content": [{"type": "output_text", "text": f"Reading slice {i}"}],
    }]}


def _sidecar_history(wire: str, with_sidecar: bool, tasks: int, pad: int) -> list[dict[str, Any]]:
    def caller(i: int) -> dict[str, Any]:
        row = {"role": "assistant", "content": f"Reading slice {i}", "tool_calls": [_call(f"call_{i:02d}", "read_file", {"n": i})]}
        return {**row, **_sidecar(wire, i)} if with_sidecar else row

    def result(i: int) -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": f"call_{i:02d}", "content": f"slice {i} " + "x" * pad}

    history: list[dict[str, Any]] = [{"role": "system", "content": "system prompt"}]
    for i in range(1, tasks):
        history += [{"role": "user", "content": f"task {i}"}, caller(i), result(i), {"role": "assistant", "content": f"done {i}"}]
    return history + [{"role": "user", "content": f"task {tasks}"}, caller(tasks), result(tasks)]


def _wire_text(wire: str, messages: list[dict[str, Any]]) -> str:
    messages = copy.deepcopy(messages)
    if wire == "anthropic":
        return json.dumps(convert_messages_to_anthropic(messages, base_url="https://api.anthropic.com", model="claude-sonnet-5-5"))
    if wire == "bedrock":
        return json.dumps(convert_messages_to_converse(messages), default=str)
    return json.dumps(_chat_messages_to_responses_input(messages, current_issuer_kind="openai", current_issuer_model="gpt-5"))


@_SOME
@given(wire=st.sampled_from(["anthropic", "bedrock", "codex"]), with_sidecar=st.booleans(),
       tasks=st.integers(min_value=4, max_value=7), pad=st.integers(min_value=100, max_value=600))
def test_compaction_summary_reaches_every_wire_whatever_the_carrier_replays(llm, wire, with_sidecar, tasks, pad):
    _script(llm, Text(f"{_MARKER}: earlier tasks done; nothing pending."))
    compressor = _compressor(llm, protect_first_n=3, protect_last_n=6, config_context_length=100_000)

    compressed = compressor.compress(_sidecar_history(wire, with_sidecar, tasks, pad))

    assert _summary_requests(llm), "setup: no compaction ran"
    assert _MARKER in json.dumps(compressed)
    assert _MARKER in _wire_text(wire, compressed)


# ---- the Skill Safety Rule rides a compacted transcript exactly once ----------------------------------------


def _skill_transcript(filler: int, skill: str, skill_chars: int, bigs: list[int], small: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(filler):
        messages += [{"role": "user", "content": f"q{i} " + "facts " * 300},
                     {"role": "assistant", "content": f"a{i} " + "detail " * 1500}]
    messages.append({"role": "user", "content": "build the pdf"})
    calls = [("skill_view", {"name": skill}, "P" * skill_chars)]
    calls += [("terminal", {"cmd": "ls"}, ch * size) for ch, size in zip("ABCD", bigs)]
    calls += [("terminal", {"cmd": "ls"}, "ok")] * small
    for i, (tool, args, content) in enumerate(calls):
        messages += _round(f"c{i}", tool, args, content)
    return messages + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "latest ask"}]


@_FEW
@given(filler=st.integers(min_value=24, max_value=34), skill=_WORD, skill_chars=st.integers(min_value=8_500, max_value=14_000),
       bigs=st.lists(st.integers(min_value=8_500, max_value=12_000), min_size=2, max_size=4),
       small=st.integers(min_value=4, max_value=7))
@example(filler=30, skill="pdf", skill_chars=9_000, bigs=[9_000, 9_000], small=5)
def test_prune_only_then_full_compaction_carries_one_skill_safety_rule(llm, filler, skill, skill_chars, bigs, small):
    """Prune-only rules the ``skill_view`` stub; a later full compaction keeps that stub beside its own handoff.
    The rule must still appear exactly once."""
    transcript = _skill_transcript(filler, skill, skill_chars, bigs, small)
    _script(llm, Text("## Goal\nOld chat.\n\n## Completed Actions\n1. talked."))
    compressor = _compressor(llm, config_context_length=1_000_000, threshold_percent=0.5, protect_first_n=2,
                             protect_last_n=4, proactive_prune_tokens=48_000, proactive_prune_min_result_chars=8_000)

    pruned, count = compressor.prune_tool_results_only(transcript, current_tokens=120_000)
    assert count and _text(pruned).count(SKILL_SAFETY_RULE) == 1

    compacted = compressor.compress(pruned, force=True)

    assert _flagged(compacted), "setup: the full compaction did not commit"
    assert SKILL_PRUNED_MARKER_PREFIX in _text(compacted)
    assert _text(compacted).count(SKILL_SAFETY_RULE) == 1


# ---- a demoted skill body keeps its reload marker through the next compaction ------------------------------


@_FEW
@given(skill=_WORD.map(lambda w: f"skill-{w}"), body=st.integers(min_value=2_000, max_value=6_000),
       later=st.integers(min_value=8, max_value=12))
def test_skill_reload_marker_survives_the_next_compaction(llm, skill, body, later):
    _script(llm, Text("## Goal\nSynthetic work is recorded."), Text("## Goal\nSynthetic work is recorded."))
    compressor = _compressor(llm, config_context_length=100_000, protect_first_n=0, protect_last_n=3, tail_mode="lean")
    compressor.tail_token_budget = 2000
    compressor.bind_session_state(session_id="0123abcd-4567-89ef-0123-456789abcdef")
    fresh = [row for i in range(_LEAN_TAIL_KEEP_TOOL_ROUNDS)
             for row in _round(f"fresh-{i}", "terminal", {"command": f"echo {i}"}, f"Step {i} done.")]
    for row in fresh:
        if row["role"] == "tool":
            row["tool_name"] = "terminal"
    rows = [
        {"role": "system", "content": "Synthetic test conversation."},
        {"role": "user", "content": "Summarize the completed earlier work."},
        {"role": "assistant", "content": "Old notes " + "x" * 40_000},
        *_round("older-terminal", "terminal", {"command": "old-job"}, "Earlier output " + "o" * 8000),
        {"role": "user", "content": "Continue the current work."},
        *_round("skill-1", "skill_view", {"name": skill}, "Skill instructions " + "s" * body),
        *fresh,
        {"role": "assistant", "content": "All rounds completed."},
    ]
    rows[-len(fresh) - 2]["tool_name"] = "skill_view"

    first = compressor.compress([*rows, {"role": "user", "content": "Report the current work."}], force=True)
    stub = next(r["content"] for r in first if r.get("role") == "tool" and r.get("tool_call_id") == "skill-1")
    assert len(stub) > cc._PRUNE_MIN_CHARS and cc._extract_pruned_skill_names(stub) == [skill]

    newer = [{"role": "assistant", "content": "Reported."}, {"role": "user", "content": "Next task."}]
    for i in range(later):
        newer += _round(f"later-{i}", "terminal", {"command": f"echo later {i}"}, f"Later step {i} " + "l" * 1400)
    second = compressor.compress([*first, *newer, {"role": "assistant", "content": "Done."}], force=True)

    assert compressor.compression_count == 2 and not compressor._last_summary_fallback_used
    assert skill in cc._extract_pruned_skill_names(_text(second)), "reload marker lost at the next compaction"


# ---- an auto-resolved summary model that fails falls back to the main model --------------------------------

_AUX_FAILURES = {
    "empty": lambda: Text("   "),
    "missing model": lambda: Error(404, "model not found"),
}


@_FEW
@given(blank=st.sampled_from(["", "   ", "\n\t "]), answer=_SENTENCE, turns=st.lists(_SENTENCE, min_size=2, max_size=6))
def test_auto_resolved_summary_model_failure_retries_once_on_the_main_model(llm, hermes_home, blank, answer, turns):
    """``auxiliary.compression`` names another model, so the summary call resolves it without ``summary_model``.
    A proxy answering it with HTTP 200 and a blank body must hand the summary to the main model once, and name the
    model that failed for the warning."""
    hermes_home.write_config({"auxiliary": {"compression": {
        "provider": "custom", "base_url": llm.base_url, "api_key": "sk-fake-test", "model": "aux-model"}}})
    llm.reset(aux=lambda req: Text(blank) if req["body"].get("model") == "aux-model"
              else Text(f"summary via main model {answer}"))
    compressor = _compressor(llm)
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]

    result = compressor._generate_summary(rows)

    assert [body.get("model") for body in _summary_requests(llm)] == ["aux-model", MODEL_ID]
    assert result is not None and f"summary via main model {answer}" in result
    assert compressor._last_aux_model_failure_model == "aux-model"


# ---- structural no-op backoff: defer, never strike ---------------------------------------------------------


@_SOME
@given(extra=st.lists(_SENTENCE, max_size=3))
def test_too_few_messages_backs_off_without_a_strike_until_the_chat_compacts(llm, extra):
    _script(llm)
    compressor = _compressor(llm, threshold_percent=0.85, protect_first_n=1, protect_last_n=1, config_context_length=100_000)
    messages = [{"role": "system", "content": "system prompt"},
                *({"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(extra))]

    result = compressor.compress(messages, current_tokens=90_000)

    assert result == messages and not _summary_requests(llm)
    assert compressor._ineffective_compression_count == 0
    assert (compressor._last_compression_telemetry or {}).get("failure_class") == "insufficient_messages"
    should, reason = compressor.should_compress_info(prompt_tokens=300_000)
    assert should is False and reason is not None and reason.startswith("structural_backoff:")
    assert compressor._compression_block_reason().startswith("structural_backoff:")

    # A manual compaction of a grown transcript commits a boundary and lifts the backoff.
    grown = [messages[0], {"role": "user", "content": "CONTEXT SUMMARY (from previous session):\nold summary body"}]
    for i in range(4):
        grown += [{"role": "assistant", "content": f"work {i} " + "w" * 300}, {"role": "user", "content": f"ask {i}"}]
    compacted = compressor.compress(grown, force=True)
    assert len(compacted) < len(grown) and _summary_requests(llm)
    assert compressor._structural_no_op_backoff_until == 0.0
    assert compressor.should_compress_info(prompt_tokens=300_000) == (True, None)


# ---- pre-LLM feasibility skip: after a strike, never on force, streak-neutral -------------------------------


def _small_middle(pairs: int, fat_tail: bool) -> list[dict[str, Any]]:
    msgs = [{"role": "system", "content": "system prompt"}]
    for i in range(pairs):
        msgs += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": "short reply"}]
    if fat_tail:
        for i in range(4):
            msgs += [{"role": "user", "content": f"recent request {i}"}, {"role": "assistant", "content": "big result " + "x" * 20_000}]
    return msgs


@_SOME
@given(pairs=st.integers(min_value=8, max_value=14), strike=st.booleans(), force=st.booleans(), fat_tail=st.booleans())
@example(pairs=10, strike=True, force=False, fat_tail=True)
@example(pairs=10, strike=True, force=False, fat_tail=False)
def test_feasibility_skip_needs_a_strike_ignores_force_and_never_moves_the_streak(llm, pairs, strike, force, fat_tail):
    compressor = _compressor(llm, threshold_percent=0.85, protect_first_n=2, protect_last_n=2, config_context_length=100_000,
                             tail_mode="legacy" if fat_tail else "lean")
    if strike:
        compressor.record_rejected_compaction()  # one real pre-commit rejection = one ineffective strike
    skipped = strike and not force
    for round_ in range(2):
        _script(llm)
        msgs = _small_middle(pairs, fat_tail)
        out = compressor.compress(msgs, force=force)

        assert bool(_summary_requests(llm)) is not skipped
        assert compressor._ineffective_compression_count == int(strike)
        assert compressor._prellm_skip_count == (round_ + 1 if skipped else 0)
        assert compressor._last_feasibility_skip is skipped
        assert len(out) < len(msgs) and compressor._last_compression_made_progress is True
        compressor.record_completed_compaction(used_fallback=compressor._last_summary_fallback_used,
                                               feasibility_skip=compressor._last_feasibility_skip)
        assert compressor._fallback_compression_streak == 0
        assert not compressor._automatic_compression_blocked_locally()


@_FEW
@given(pairs=st.integers(min_value=8, max_value=12))
def test_a_failed_summary_on_a_fat_middle_is_not_skipped_and_feeds_the_streak(llm, pairs):
    llm.reset(aux=lambda _req: Error(404, "model not found"))
    compressor = _compressor(llm, threshold_percent=0.85, protect_first_n=2, protect_last_n=2, config_context_length=100_000)
    compressor.record_rejected_compaction()
    msgs = [{"role": "system", "content": "system prompt"}]
    for i in range(pairs):
        msgs += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": "filler " * 3000}]

    compressor.compress(list(msgs), force=False)

    assert _summary_requests(llm)
    assert compressor._last_feasibility_skip is False and compressor._last_summary_fallback_used is True
    compressor.record_completed_compaction(used_fallback=compressor._last_summary_fallback_used,
                                           feasibility_skip=compressor._last_feasibility_skip)
    assert compressor._fallback_compression_streak == 1


@_PURE
@given(events=st.lists(st.tuples(st.booleans(), st.booleans()), max_size=12))
def test_fallback_streak_counts_fallback_boundaries_resets_on_success_and_ignores_skips(events):
    compressor = ContextCompressor(model="m", quiet_mode=True, config_context_length=100_000)
    streak = 0
    for used_fallback, skip in events:
        compressor.record_completed_compaction(used_fallback=used_fallback, feasibility_skip=skip)
        if not skip:
            streak = streak + 1 if used_fallback else 0
        assert compressor._fallback_compression_streak == streak
        assert compressor._structural_no_op_backoff_until == 0.0


@_PURE
@given(invalid=st.one_of(st.integers(max_value=0), st.text().filter(lambda s: not s.strip().lstrip("+-").isdigit()),
                         st.just(None)),
       valid=st.integers(min_value=1, max_value=50_000))
def test_max_tokens_coerces_to_a_positive_int_or_no_reservation(invalid, valid):
    def build(max_tokens: Any) -> ContextCompressor:
        return ContextCompressor(model="m", quiet_mode=True, max_tokens=max_tokens, config_context_length=200_000)

    baseline = build(None)
    bad = build(invalid)
    assert bad.max_tokens is None
    assert bad.threshold_tokens == baseline.threshold_tokens
    good = build(valid)
    assert good.max_tokens == valid and isinstance(good.threshold_tokens, int) and good.threshold_tokens > 0


# ---- archives: summarize the originals first, archive byte-exact after, never before -----------------------


@_FEW
@given(msgs=_read_transcript(), small=st.sampled_from(["", "receipt: command completed", "[Duplicate tool output: receipt]"]),
       pick=st.integers(min_value=0, max_value=10_000))
def test_summary_reads_original_results_and_archives_land_byte_exact_only_after_it(llm, hermes_home, msgs, small, pick):
    home = Path(hermes_home)
    compressor = _compressor(llm)
    compressor.bind_session_state(session_id="s1")
    _working, pruned, start, end = compressor._plan_compaction_window(msgs)
    assert pruned and start < end <= len(msgs)
    window_tools = [i for i in range(start, end) if msgs[i].get("role") == "tool"]
    target = window_tools[pick % len(window_tools)]
    msgs[target]["content"] = small or "DISTINCTIVEORIGINAL7731 " + msgs[target]["content"]
    originals = _originals(msgs)
    before = _archives(home)
    at_call: list[int] = []

    def answer(_req: dict[str, Any]) -> Any:
        at_call.append(len(_archives(home) - before))
        return Text(_SUMMARY)

    llm.reset(aux=answer)
    compressed = compressor.compress(msgs, current_tokens=compressor.threshold_tokens + 1)

    assert _flagged(compressed)
    (request,) = _summary_requests(llm)
    prompt = _text(request["messages"])
    assert (small or "DISTINCTIVEORIGINAL7731") in prompt
    assert ARCHIVE_POINTER_SEP not in prompt  # the summarizer never reads pointers
    assert at_call == [0]  # nothing was written before the summary existed
    files = _archives(home) - before
    assert files and {f.read_bytes() for f in files} <= {str(b).encode("utf-8") for b in originals.values()}
    committed = _text(compressed)
    # Every archive stays reachable: the list is the newest suffix that fits the cap, and omitted pointers are
    # counted on its overflow line (they keep their original in session history, never their file's loss).
    _archive_list_is_bounded(committed, _unlisted_archives(files, msgs, committed))
    for row in compressed:
        if row.get("role") == "tool" and ARCHIVE_POINTER_SEP in str(row.get("content")):
            (path,) = _pointer_paths(row["content"])
            assert path.parent == home / "cache" / "pruned"
            assert path.read_bytes() == str(originals[row["tool_call_id"]]).encode("utf-8")
    # Nothing a summary replaced is lost: each window result that left the transcript has its bytes on disk.
    kept_ids = {r.get("tool_call_id") for r in compressed if r.get("role") == "tool"}
    on_disk = {f.read_bytes() for f in files}
    for i in window_tools:
        if msgs[i]["tool_call_id"] not in kept_ids:
            assert str(msgs[i]["content"]).encode("utf-8") in on_disk


def _long_home(home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The isolated home's config moved onto a deliberately long path, so ``display_hermes_home`` makes every
    pointer long enough that ``ARCHIVE_LIST_MAX_CHARS`` -- not the temp dir's name -- decides how many fit."""
    long_home = home / ("long-hermes-home-" + "x" * 90)
    long_home.mkdir()
    for name in ("config.yaml", ".env"):
        if (home / name).exists():
            shutil.copyfile(home / name, long_home / name)
    monkeypatch.setenv("HERMES_HOME", str(long_home))
    return long_home


def test_archive_list_cap_keeps_the_newest_suffix_and_counts_the_rest(llm, hermes_home, monkeypatch):
    """A display path long enough to push 30-plus pointers past ``ARCHIVE_LIST_MAX_CHARS``: the committed list
    keeps the newest that fit, counts the exact number it left out, and every archive stays byte-exact."""
    home = _long_home(Path(hermes_home), monkeypatch)
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(40):
        msgs += _round(f"call_{i}", "read_file", {"path": f"f{i}.py"}, f"{i}|" + chr(65 + i % 26) * 9_000)
    msgs += [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]
    compressor = _compressor(llm)
    _script(llm)

    compressed = compressor.compress(list(msgs), current_tokens=compressor.threshold_tokens + 1)

    assert _flagged(compressed)
    committed = _text(compressed)
    files = _archives(home)
    index, = [f for f in files if f.name.startswith("manifest-")]
    files.remove(index)
    expected = _unlisted_archives(files, msgs, committed)
    missing = _archive_list_is_bounded(committed, expected)
    assert missing > 0  # the cap triggered; a short temp dir would list every pointer and prove nothing
    by_ref = {f"cache/pruned/{f.name}": f for f in files}
    omitted = [by_ref[ref] for ref in expected[:missing]]  # the OLDEST pointers are the ones dropped
    indexed = index.read_text(encoding="utf-8")
    assert all(f.name in indexed for f in omitted)
    assert {f.read_bytes() for f in omitted} <= {str(m["content"]).encode("utf-8") for m in msgs
                                                 if m.get("role") == "tool"}


@_FEW
@given(msgs=_read_transcript(), failure=st.sampled_from(sorted(_AUX_FAILURES)))
def test_an_aborted_summary_writes_no_archive(llm, hermes_home, msgs, failure):
    llm.reset(aux=lambda _req: _AUX_FAILURES[failure]())
    compressor = _compressor(llm, abort_on_summary_failure=True)
    before = _archives(Path(hermes_home))

    out = compressor.compress(msgs, current_tokens=compressor.threshold_tokens + 1)

    assert _summary_requests(llm)
    assert not _flagged(out)
    assert _archives(Path(hermes_home)) == before


@_FEW
@given(msgs=_read_transcript())
def test_unwritable_archives_keep_results_unpointed_and_the_compaction_still_commits(llm, hermes_home, msgs):
    _script(llm)
    compressor = _compressor(llm)
    folder = Path(hermes_home) / "cache" / "pruned"
    with _read_only(folder):
        before = _archives(Path(hermes_home))
        compressed = compressor.compress(msgs, current_tokens=compressor.threshold_tokens + 1)
        assert _archives(Path(hermes_home)) == before
    assert _flagged(compressed)
    assert not any(ARCHIVE_POINTER_SEP in str(r.get("content")) for r in compressed if r.get("role") == "tool")


@_SOME
@given(text=_SENTENCE, chars=st.integers(min_value=300, max_value=6_000), structured=st.booleans(), writable=st.booleans())
def test_window_offload_archives_or_reports_every_result(llm, hermes_home, text, chars, structured, writable):
    """A structured text result becomes a string stub naming a byte-exact JSON archive with no stale ``api_content``;
    an unwritable archive leaves the row whole and is counted as failed, never stubbed without a file."""
    body: Any = [{"type": "text", "text": f"Important {text} " + "Q" * chars}] if structured else f"Important {text} " + "Q" * chars
    msgs = _round("structured", "read_file", {"path": "x"}, copy.deepcopy(body))
    if structured:
        msgs[1]["api_content"] = copy.deepcopy(body)
    folder = Path(hermes_home) / "cache" / "pruned"
    if writable:
        projected, count, written, failed = _compressor(llm)._offload_window_results(msgs, 0, len(msgs))
    else:
        with _read_only(folder):
            projected, count, written, failed = _compressor(llm)._offload_window_results(msgs, 0, len(msgs))
    assert msgs[1]["content"] == body  # the source transcript stays untouched
    if not writable:
        assert (count, written, failed) == (0, [], 1)
        assert projected[1]["content"] == body
        return
    assert count == 1 and len(written) == 1 and failed == 0
    stub = projected[1]["content"]
    assert isinstance(stub, str) and ARCHIVE_POINTER_SEP in stub
    (path,) = _pointer_paths(stub)
    expected = json.dumps(body, ensure_ascii=False) if structured else body
    assert path.read_bytes() == expected.encode("utf-8")
    assert "api_content" not in projected[1]


@_SOME
@given(stale=st.integers(min_value=1, max_value=8), chars=st.integers(min_value=1_500, max_value=4_000),
       tail_start=st.integers(min_value=1, max_value=2))
def test_lean_tail_demotion_archives_each_demoted_original_once(hermes_home, stale, chars, tail_start):
    """Rounds older than the newest ``_LEAN_TAIL_KEEP_TOOL_ROUNDS`` in the tail become stubs naming byte-exact archives."""
    rounds = _LEAN_TAIL_KEEP_TOOL_ROUNDS + stale
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(rounds):
        msgs += _round(f"d{rounds}_{chars}_{i}", "read_file", {"path": f"f{i}.py"}, f"line {i}\n" + chr(65 + i % 26) * chars)
    msgs += [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]
    originals = _originals(msgs)
    home = Path(hermes_home)
    before = _archives(home)

    demoted, count = demote_stale_tail_tools(msgs, tail_start, "s1")

    pointed = [r for r in demoted if r.get("role") == "tool" and ARCHIVE_POINTER_SEP in str(r.get("content"))]
    assert count and len(pointed) == count
    for row in pointed:
        (path,) = _pointer_paths(row["content"])
        assert path.read_bytes() == originals[row["tool_call_id"]].encode("utf-8")
    again, _ = demote_stale_tail_tools(demoted, tail_start, "s1")  # an archived stub is never archived twice
    assert again == demoted and len(_archives(home) - before) == count
