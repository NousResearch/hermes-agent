"""MoA guidance keeps the position it was first sent at, so every aggregator request appends to the last one.

Issue #148675: guidance re-attached at the tail on every tool step made each request diverge from the
previous one exactly where the provider had cached it, so long tool loops re-billed the whole chat.
"""

import copy
import itertools

import pytest

from agent import moa_loop
from agent.conversation_loop import _peel_moa_guidance
from agent.prompt_caching import strip_anthropic_cache_control
from tests.agent.test_moa_fanout_cadence import _cadence_config, _install_fake_llm, _iteration_messages


@pytest.fixture
def make_facade(monkeypatch, tmp_path):
    def make(fanout):
        _cadence_config(tmp_path / ".hermes", fanout)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        _install_fake_llm(monkeypatch, [])
        return moa_loop.MoAChatCompletions("review")
    return make


def _turns(count, steps):
    """Canonical (guidance-free) transcripts of ``count`` user turns, one per request."""
    history = [{"role": "system", "content": "sys"}]
    for turn in range(count):
        requests = list(_iteration_messages([*history, {"role": "user", "content": f"task {turn}"}], steps))
        yield from requests
        history = [*requests[-1], {"role": "assistant", "content": f"answer {turn}"}]


def _is_guidance(message):
    return message["role"] == "user" and str(message["content"]).startswith("[Mixture of Agents reference context]")


@pytest.mark.parametrize("fanout", ["user_turn", "every_n:3", "per_iteration"])
def test_requests_only_append_across_tool_steps_and_turns(make_facade, fanout):
    facade = make_facade(fanout)
    previous = []
    for transcript in _turns(3, 5):
        prepared = facade.prepare(transcript)
        assert prepared["messages"][: len(previous)] == previous
        assert [m for m in prepared["messages"] if not _is_guidance(m)] == transcript
        assert any(m["content"] == prepared["guidance"] for m in prepared["messages"])
        previous = prepared["messages"]


def test_guidance_never_separates_a_tool_call_from_its_result(make_facade):
    facade = make_facade("per_iteration")
    for transcript in _turns(2, 4):
        messages = facade.prepare(transcript)["messages"]
        for before, after in itertools.pairwise(messages):
            assert not (before.get("tool_calls") and _is_guidance(after))


def test_preparing_the_same_step_again_changes_nothing(make_facade):
    facade = make_facade("every_n:3")
    for transcript in _turns(2, 4):
        assert facade.prepare(transcript)["messages"] == facade.prepare(copy.deepcopy(transcript))["messages"]


def test_compression_drops_old_blocks_but_keeps_the_current_advice(make_facade):
    facade = make_facade("user_turn")
    for transcript in _turns(3, 3):
        prepared = facade.prepare(transcript)
    compressed = [transcript[0], {"role": "assistant", "content": "summary"}, *transcript[-5:]]

    rebased = facade.rebase_prepared_request(prepared, compressed)

    guidance = [i for i, m in enumerate(rebased["messages"]) if _is_guidance(m)]
    assert len(guidance) == 1
    assert rebased["messages"][guidance[0]]["content"] == prepared["guidance"]
    assert rebased["messages"][guidance[0] - 1] == {"role": "user", "content": "task 2"}


def test_replayed_guidance_is_bounded(make_facade, monkeypatch):
    monkeypatch.setattr(moa_loop, "_MAX_REPLAYED_GUIDANCE_CHARS", 1500)
    facade = make_facade("user_turn")
    for transcript in _turns(12, 2):
        prepared = facade.prepare(transcript)
        assert sum(len(m["content"]) for m in prepared["messages"] if _is_guidance(m)) <= 1500
        assert prepared["guidance"] in [m["content"] for m in prepared["messages"]]


def test_cache_planning_keeps_positions_and_never_marks_guidance(make_facade):
    facade = make_facade("every_n:3")
    for transcript in _turns(2, 5):
        prepared = facade.prepare(transcript)
        planned, _tools = facade._plan_aggregator_cache(
            prepared["messages"], [], prepared["guidance_rows"],
            {"provider": "anthropic", "model": "claude-opus-5-6", "api_mode": "anthropic_messages",
             "base_url": "https://api.anthropic.com"},
        )
        assert [_is_guidance(m) for m in planned] == [_is_guidance(m) for m in prepared["messages"]]
        assert "cache_control" in repr(planned)
        assert not any("cache_control" in repr(m) for m in planned if _is_guidance(m))


def test_failover_removes_every_block(make_facade):
    facade = make_facade("every_n:3")
    for transcript in _turns(3, 5):
        prepared = facade.prepare(transcript)
    peeled = _peel_moa_guidance(prepared["messages"], prepared)
    strip_anthropic_cache_control(peeled)
    assert peeled == transcript


def _with_call(arguments="{}", image="AAAA"):
    """One finished turn whose tool call and image can be rewritten without touching any visible text."""
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "next"},
    ]


@pytest.mark.parametrize("rewrite", [{"arguments": '{"path": "b"}'}, {"image": "BBBB"}])
def test_rewriting_an_argument_or_image_drops_the_guidance_after_it(rewrite):
    messages = _with_call()
    placed = moa_loop._place_guidance([], messages[:4], "old advice", fresh=True)
    assert [b.text for b in moa_loop._place_guidance(placed, messages, "new advice", fresh=True)] == ["old advice", "new advice"]

    kept = moa_loop._place_guidance(placed, _with_call(**rewrite), "new advice", fresh=True)

    assert [block.text for block in kept] == ["new advice"]


def test_cache_decoration_does_not_count_as_a_rewrite():
    messages = _with_call()
    placed = moa_loop._place_guidance([], messages, "advice", fresh=True)
    decorated = copy.deepcopy(messages)
    marker = {"type": "ephemeral"}
    decorated[0]["content"] = [{"type": "text", "text": "sys", "cache_control": marker}]
    decorated[1]["content"][-1]["cache_control"] = marker
    decorated[3]["cache_control"] = marker

    assert moa_loop._place_guidance(placed, decorated, None, fresh=False) == placed


def test_disabling_the_preset_sends_the_transcript_without_earlier_guidance(make_facade, monkeypatch):
    facade = make_facade("user_turn")
    first, second = list(_turns(2, 1))
    assert facade.prepare(first)["guidance"]
    preset, raw = moa_loop._resolve_preset_cached("review")
    monkeypatch.setattr(moa_loop, "_resolve_preset_cached", lambda name: ({**preset, "enabled": False}, raw))

    prepared = facade.prepare(second)

    assert prepared["guidance"] is None
    assert prepared["messages"] == second


def test_a_user_message_equal_to_the_guidance_is_not_removed(make_facade):
    facade = make_facade("user_turn")
    transcript = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    guidance = facade.prepare(transcript)["guidance"]
    quoted = [*transcript, {"role": "assistant", "content": "ok"}, {"role": "user", "content": guidance}]

    prepared = facade.prepare(quoted)

    assert _peel_moa_guidance(prepared["messages"], prepared) == quoted


def test_catalog_plugins_can_still_attach_and_plan_a_trailing_block():
    """hermes-council 1.1.0 imports these names and passes its guidance to the planner as one string."""
    from agent.moa_loop import (
        _attach_reference_guidance, _tool_activity_since_last_user, peel_reference_guidance,
    )

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    attached = copy.deepcopy(messages)
    _attach_reference_guidance(attached, "council advice")
    assert peel_reference_guidance(attached, "council advice") == messages

    planned, _tools = moa_loop.MoAChatCompletions("review")._plan_aggregator_cache(
        attached, [], "council advice",
        {"provider": "anthropic", "model": "claude-opus-5-6", "api_mode": "anthropic_messages",
         "base_url": "https://api.anthropic.com"},
    )
    assert planned[-1] == {"role": "user", "content": "council advice"}
    assert "cache_control" in repr(planned[-2])
