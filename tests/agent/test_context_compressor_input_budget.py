"""Summary input spends the aggregate budget via water-filling before clipping or sampling."""

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.summary_input import water_fill_cap


def _compressor(mode):
    return ContextCompressor(
        model="test-model", quiet_mode=True, tail_mode=mode,
        config_context_length=200_000,
    )


def _capture_messages(compressor, messages):
    response = MagicMock()
    response.choices[0].message.content = "## Historical Task Snapshot\nContinue the task."
    with patch("agent.context_compressor.call_llm", return_value=response) as call:
        assert compressor._generate_summary(messages) is not None
    assert call.call_count == 1
    return call.call_args.kwargs["messages"]


def _sent_turn_chars(mode, sent, compressor, turns):
    if mode == "lean":
        return sum(
            len(m.get("content") or "") + sum(len(tc["function"]["arguments"]) for tc in m.get("tool_calls") or ())
            for m in sent[1:-1]
        )
    transcript = sent[-1]["content"].removeprefix("TURNS TO SUMMARIZE:\n")
    transcript = transcript.removesuffix(compressor._summary_language_anchor(turns))
    return len(transcript)


def _all_sent_text(mode, sent):
    if mode == "lean":
        parts = []
        for m in sent[1:-1]:
            if m.get("content"):
                parts.append(m["content"])
            for tc in m.get("tool_calls") or ():
                parts.append(tc["function"]["arguments"])
        return "\n".join(parts)
    return sent[-1]["content"]


def test_water_fill_cap_maximizes_uniform_cap_within_budget():
    assert water_fill_cap([], 100) == 0
    assert water_fill_cap([100, 200], 0) == 0
    assert water_fill_cap([100, 200], 500) == 200
    # 10 short (1k) + 10 medium (12k) + 1 giant (80k) inside 160k -> short & medium intact, giant gets 30k.
    lengths = [1_000] * 10 + [12_000] * 10 + [80_000]
    cap = water_fill_cap(lengths, 160_000)
    assert cap == 30_000
    assert sum(min(x, cap) for x in lengths) <= 160_000
    assert sum(min(x, cap + 1) for x in lengths) > 160_000


@pytest.mark.parametrize("mode", ["lean", "legacy"])
def test_fitting_window_keeps_long_message_and_tool_arguments(mode):
    compressor = _compressor(mode)
    fact = "The selected colour is violet."
    body = "a" * 5000 + fact + "b" * (5000 - len(fact))
    arguments = '{"text": "' + "c" * 1600 + "keep this tool detail" + "d" * 1300 + '"}'
    messages = [
        {"role": "user", "content": body},
        {"role": "assistant", "content": "Writing.", "tool_calls": [
            {"id": "call_1", "function": {"name": "write_file", "arguments": arguments}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    sent = _capture_messages(compressor, messages)
    if mode == "lean":
        assert any(m["role"] == "user" and body in m["content"] for m in sent[1:-1])
        caller = next(m for m in sent[1:-1] if m.get("tool_calls"))
        assert caller["tool_calls"][0]["function"]["arguments"] == arguments
    else:
        prompt = sent[-1]["content"]
        assert body in prompt
        assert arguments in prompt
    # Micro-compaction still uses the default, individually clipped serializer.
    micro_input = compressor._serialize_for_summary(messages)
    assert fact not in micro_input
    assert "keep this tool detail" not in micro_input


@pytest.mark.parametrize("mode", ["lean", "legacy"])
def test_water_filling_protects_medium_middles_from_giant_outlier(mode):
    """A single huge tool result must not force 10k-char turns off a 6k cliff."""
    compressor = _compressor(mode)
    needles = [f"MIDDLE_NEEDLE_{i:02d}" for i in range(10)]
    messages = []
    for i, needle in enumerate(needles):
        body = "a" * 5000 + needle + "b" * 5000
        messages.append({"role": "user", "content": body})
    long_args = json.dumps({"content": "c" * 1600 + "TOOL_ARG_NEEDLE" + "d" * 1600})
    messages.append({
        "role": "assistant",
        "content": "Running big command.",
        "tool_calls": [{"id": "big_1", "function": {"name": "write_file", "arguments": long_args}}],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": "big_1",
        "content": "HEAD_SENTINEL " + ("z" * 120_000) + " TAIL_SENTINEL",
    })
    telemetry = compressor._begin_compression_telemetry(current_tokens=1_000_000)
    sent = _capture_messages(compressor, messages)
    text = _all_sent_text(mode, sent)
    for needle in needles:
        assert needle in text
    assert "TOOL_ARG_NEEDLE" in text
    assert "HEAD_SENTINEL" in text and "TAIL_SENTINEL" in text
    assert _sent_turn_chars(mode, sent, compressor, messages) <= compressor._SUMMARY_INPUT_MAX_CHARS
    # Giant outlier keeps far more than the old 6k cliff (gets ~50k+ remaining budget).
    assert telemetry["summary_input_sampled_chars"] > 140_000
    assert telemetry["summary_input_chars"] == (
        telemetry["summary_input_sampled_chars"] + telemetry["summary_input_omitted_chars"]
    )
    assert telemetry["summary_input_omitted_chars"] > 0
    if mode == "lean":
        assert telemetry["summary_input_elided_record_count"] == 0
        caller = next(m for m in sent[1:-1] if m.get("tool_calls"))
        assert caller["tool_calls"][0]["function"]["arguments"] == long_args


@pytest.mark.parametrize("mode", ["lean", "legacy"])
@pytest.mark.parametrize("oversized", [False, True])
def test_oversized_window_serializes_once_stays_bounded_and_tracks_coverage(mode, oversized):
    compressor = _compressor(mode)
    body = "x" * (10_000 if oversized else 1000)
    messages = [{"role": "user", "content": f"record-{i}: {body}"} for i in range(40)]
    telemetry = compressor._begin_compression_telemetry(current_tokens=1_000_000)
    orig_serialize = compressor._serialize_records_for_summary
    with patch.object(compressor, "_serialize_records_for_summary", wraps=orig_serialize) as spy:
        sent = _capture_messages(compressor, messages)
    assert spy.call_count == 1
    assert _sent_turn_chars(mode, sent, compressor, messages) <= compressor._SUMMARY_INPUT_MAX_CHARS
    input_chars = sum(len(f"[USER]: {msg['content']}") for msg in messages)
    assert telemetry["summary_input_chars"] == input_chars
    assert telemetry["summary_input_sampled_chars"] + telemetry["summary_input_omitted_chars"] == input_chars
    if oversized:
        assert telemetry["summary_input_omitted_chars"] > 0
    else:
        assert telemetry["summary_input_omitted_chars"] == 0


@pytest.mark.parametrize("mode", ["lean", "legacy"])
def test_pem_secret_straddling_water_fill_cut_is_redacted(mode):
    compressor = _compressor(mode)
    pem = "-----BEGIN PRIVATE KEY-----\n" + ("A" * 60_000) + "\n-----END PRIVATE KEY-----"
    messages = [
        {"role": "user", "content": "x" * 100_000},
        {"role": "user", "content": "key: " + pem + " end"},
    ]
    sent = _capture_messages(compressor, messages)
    text = _all_sent_text(mode, sent)
    assert "BEGIN PRIVATE KEY" not in text
    assert "A" * 1000 not in text
    assert _sent_turn_chars(mode, sent, compressor, messages) <= compressor._SUMMARY_INPUT_MAX_CHARS
