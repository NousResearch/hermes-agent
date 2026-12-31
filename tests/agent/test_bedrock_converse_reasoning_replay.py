"""Claude reasons on Bedrock Converse, and each Converse model gets back only the reasoning it can take.

Converse is the bearer-token Claude path and the sticky fallback after a stream-denied AnthropicBedrock
error, so a Claude turn captured in Anthropic shape (``anthropic_content_blocks``) must keep its signed
thinking ahead of its toolUse. AWS docs: Claude needs the signature and all previous messages; DeepSeek-R1's
sample removes prior reasoning; Kimi K3 raises InternalServerException on prior-turn reasoning; non-Claude
models reject the ``reasoningText.signature`` field; OpenAI's reasoning GPTs (gpt-6) reject ``reasoningText``
in assistant history outright, so they get back only the reasoning they stamped themselves.
"""

from __future__ import annotations

import copy

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from agent.prompt_builder import steer_user_row
from agent.transports.bedrock import BedrockTransport
from session_rules.replay_blocks import compaction_handoff_id
from session_rules.summary_markers import _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER
from session_rules.turns import SUMMARY_PREFIX

CLAUDE = "us.anthropic.claude-opus-4-8-v1:0"


def _anthropic_bedrock_turn(question, sig, tool_id):
    """A tool turn stored by the AnthropicBedrock path, before the session fell back to Converse."""
    signed = {"type": "thinking", "thinking": f"plan {sig}", "signature": sig}
    call = {"id": tool_id, "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "", "tool_calls": [call], "reasoning_details": [signed],
         "anthropic_content_blocks": [signed, {"type": "tool_use", "id": tool_id, "name": "read_file", "input": {"path": "RAW"}}]},
        {"role": "tool", "tool_call_id": tool_id, "content": "ok"},
    ]


def _converse_turn(question, sig, tool_id):
    """A tool turn captured by the Converse normalizer for a non-Claude model (ordered sidecar)."""
    call = {"id": tool_id, "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "", "tool_calls": [call], "reasoning_content": f"own {sig}",
         "bedrock_content_blocks": [{"reasoningContent": {"text": f"own {sig}"}},
                                    {"toolUse": {"toolUseId": tool_id, "name": "read_file", "input": {"path": "a"}}}]},
        {"role": "tool", "tool_call_id": tool_id, "content": "ok"},
    ]


def _converse_history():
    turn = _converse_turn("Q1", "sig_prior", "t1")
    turn[1]["bedrock_content_blocks"][0]["reasoningContent"]["signature"] = "foreign"  # e.g. minted by Claude
    return turn + [{"role": "assistant", "content": "A1"}] + _converse_turn("Q2", "sig_loop", "t2")


def _history():
    return _anthropic_bedrock_turn("Q1", "sig_prior", "t1") + [{"role": "assistant", "content": "A1"}] + _anthropic_bedrock_turn("Q2", "sig_loop", "t2")


def _reasoning(blocks):
    return [b["reasoningContent"]["reasoningText"] for b in blocks if "reasoningContent" in b]


@pytest.mark.parametrize("carrier", ["bedrock", "anthropic", "resumed"])
def test_converse_never_replays_a_blank_signature(carrier):
    history = _anthropic_bedrock_turn("Q", "   ", "t1")
    if carrier == "resumed":
        history[1].pop("anthropic_content_blocks")
    elif carrier == "bedrock":
        history = _converse_turn("Q", "step", "t1")
        history[1]["reasoning_details"] = [{"type": "bedrock.native_assistant", "model": CLAUDE}]
        history[1]["bedrock_content_blocks"][0]["reasoningContent"]["signature"] = "\t"

    kwargs = BedrockTransport().build_kwargs(model=CLAUDE, messages=history)
    blocks = kwargs["messages"][1]["content"]
    assert not _reasoning(blocks)  # Signed models also reject a reasoningText with the signature removed.
    assert [b["toolUse"]["toolUseId"] for b in blocks if "toolUse" in b] == ["t1"]
    assert kwargs["messages"][2]["content"][0]["toolResult"]["toolUseId"] == "t1"


@pytest.mark.parametrize(
    "model, prior, loop",
    [
        (CLAUDE, [{"text": "plan sig_prior", "signature": "sig_prior"}], [{"text": "plan sig_loop", "signature": "sig_loop"}]),
        # The model's own Converse capture: prior turns follow its contract, the in-flight loop replays as captured.
        ("us.deepseek.r1-v1:0", [], [{"text": "own sig_loop"}]),
        ("global.moonshotai.kimi-k3", [], [{"text": "own sig_loop"}]),
        # gpt-oss rejects reasoningText.signature: prior turns go back as readable text only.
        ("openai.gpt-oss-120b-1:0", [{"text": "own sig_prior"}], [{"text": "own sig_loop"}]),
    ],
)
def test_converse_replays_each_models_reasoning_contract(model, prior, loop):
    """Invariant: the in-flight tool loop replays its reasoning ahead of its toolUse with redacted tool
    input; earlier turns follow the model's documented contract; a Claude signature never reaches a
    non-Claude model; history is untouched."""
    history = _history() if "claude" in model else _converse_history()
    before = copy.deepcopy(history)
    kwargs = BedrockTransport().build_kwargs(model=model, messages=history, reasoning_config={"enabled": True, "effort": "high"})

    assistants = [m["content"] for m in kwargs["messages"] if m["role"] == "assistant"]
    assert _reasoning(assistants[0]) == prior
    assert _reasoning(assistants[-1]) == loop
    assert [next(iter(b)) for b in assistants[-1] if "cachePoint" not in b] == ["reasoningContent", "toolUse"]
    assert assistants[-1][1]["toolUse"]["input"] == {"path": "a"}
    assert history == before
    if "claude" not in model:  # Claude-shaped carriers from before a /model switch stay Claude's
        switched = BedrockTransport().build_kwargs(model=model, messages=_history())
        assert "signature" not in repr(switched["messages"])


def test_claude_on_converse_requests_thinking():
    """Invariant: a reasoning config reaches Claude and Nova 2 as additionalModelRequestFields; models
    without a documented switch get none."""
    msgs = [{"role": "user", "content": "hi"}]
    cfg = {"enabled": True, "effort": "high"}
    transport = BedrockTransport()

    adaptive = transport.build_kwargs(model=CLAUDE, messages=msgs, reasoning_config=cfg)
    assert adaptive["additionalModelRequestFields"] == {
        "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "high"}}
    manual = transport.build_kwargs(model="anthropic.claude-sonnet-4-5-20250929-v1:0", messages=msgs,
                                    max_tokens=4096, reasoning_config=cfg)
    assert manual["additionalModelRequestFields"]["thinking"] == {"type": "enabled", "budget_tokens": 16000}
    assert manual["inferenceConfig"]["maxTokens"] > 16000 and manual["inferenceConfig"]["temperature"] == 1
    nova = transport.build_kwargs(model="us.amazon.nova-2-lite-v1:0", messages=msgs, max_tokens=4096, reasoning_config=cfg)
    assert nova["additionalModelRequestFields"] == {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "high"}}
    assert "maxTokens" not in nova.get("inferenceConfig", {})  # Nova: maxTokens must be unset at high
    assert "additionalModelRequestFields" not in transport.build_kwargs(
        model="meta.llama3-70b-instruct-v1:0", messages=msgs, reasoning_config=cfg)
    assert "additionalModelRequestFields" not in transport.build_kwargs(model=CLAUDE, messages=msgs)


@pytest.mark.parametrize("model, expect", [
    (CLAUDE, {"text": "plan", "signature": "SIG"}),
    ("openai.gpt-oss-120b-1:0", {"text": "plan"}),
])
def test_converse_reasoning_survives_a_reload_from_state_db(model, expect):
    """``bedrock_content_blocks`` is live-only; the persisted ``reasoning_details`` must carry the turn."""
    from agent.bedrock_adapter import convert_messages_to_converse, normalize_converse_response

    live = normalize_converse_response({"output": {"message": {"content": [
        {"reasoningContent": {"reasoningText": {"text": "plan", "signature": "SIG"}}},
        {"toolUse": {"toolUseId": "t1", "name": "read_file", "input": {"path": "a"}}},
    ]}}, "stopReason": "tool_use", "usage": {}}).choices[0].message
    reloaded = {"role": "assistant", "content": "", "reasoning_content": live.reasoning_content,
                "reasoning_details": live.reasoning_details,
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    history = [{"role": "user", "content": "Q1"}, reloaded, {"role": "tool", "tool_call_id": "t1", "content": "ok"},
               {"role": "assistant", "content": "A1"}, {"role": "user", "content": "Q2"}]
    _, msgs = convert_messages_to_converse(history, model=model)
    reasoning = [b["reasoningContent"]["reasoningText"] for b in msgs[1]["content"] if "reasoningContent" in b]
    assert reasoning == [expect]


GPT = "global.openai.gpt-6.1-sol"
OPUS = "global.anthropic.claude-opus-5-5"


def _bedrock_turn(model, tag, tool_id, *, reloaded, context=None):
    """One tool turn as the agent stores it: produced by ``model`` through the real transport (which stamps it)
    answering ``context`` (the history the request carried)."""
    transport = BedrockTransport()
    transport.build_kwargs(model=model, messages=context or [{"role": "user", "content": "x"}])
    normalized = transport.normalize_response({"output": {"message": {"role": "assistant", "content": [
        {"reasoningContent": {"reasoningText": {"text": f"think {tag}"}}},
        {"reasoningContent": {"redactedContent": f"rsn_{tag}".encode()}},
        {"toolUse": {"toolUseId": tool_id, "name": "read_file", "input": {"path": "a"}}},
    ]}}, "stopReason": "tool_use", "usage": {}})
    data = dict(normalized.provider_data)
    if reloaded:  # simulates a state.db reload: bedrock_content_blocks is live-only, reasoning_details persists
        data.pop("bedrock_content_blocks")
    call = {"id": tool_id, "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}
    return {"role": "assistant", "content": "", "tool_calls": [call], "reasoning_content": f"think {tag}", **data}


def _session(issuer, *, reloaded):
    """A prior tool turn, a final answer, then an in-flight tool loop: every assistant turn minted by ``issuer``."""
    return [
        {"role": "user", "content": "Q1"}, _bedrock_turn(issuer, "prior", "call_1", reloaded=reloaded),
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"}, {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"}, _bedrock_turn(issuer, "loop", "call_2", reloaded=reloaded),
        {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
    ]


def _replayed_reasoning(kwargs):
    return [[next(iter(b["reasoningContent"])) for b in m["content"] if "reasoningContent" in b]
            for m in kwargs["messages"] if m["role"] == "assistant" and any("toolUse" in b for b in m["content"])]


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("issuer, target, expect", [
    # The issuing model gets its own reasoning back verbatim, prior turn and in-flight loop alike, so the
    # replayed prefix never changes under it.
    (GPT, GPT, [["reasoningText", "redactedContent"]] * 2),
    # Fallback or switch to Claude, including mid-loop: Claude cannot read another family's reasoning at all.
    (GPT, OPUS, [[], []]),
    # Another GPT stalls on the blob and rejects readable reasoningText: nothing, in the loop too.
    (GPT, "global.openai.gpt-6-sol", [[], []]),
    # The reverse fallback: GPT rejects Claude's reasoningText in assistant history (#140177).
    (OPUS, GPT, [[], []]),
])
def test_cross_model_replay_drops_reasoning_the_target_cannot_take(issuer, target, expect, reloaded):
    """Invariant: a sealed redactedContent blob reaches only the model that minted it, and a reasoning GPT
    replays no reasoning it did not mint (a fallback in either direction otherwise fails every retry)."""
    history = _session(issuer, reloaded=reloaded)
    before = copy.deepcopy(history)
    kwargs = BedrockTransport().build_kwargs(model=target, messages=history)
    assert _replayed_reasoning(kwargs) == expect
    toolus = [b["toolUse"]["toolUseId"] for m in kwargs["messages"] for b in m["content"] if "toolUse" in b]
    assert toolus == ["call_1", "call_2"]
    assert history == before


@pytest.mark.parametrize("reloaded", [False, True])
def test_reasoning_gpt_own_reasoning_replays_exactly_across_user_turns(reloaded):
    """GPT's own reasoning (text, signature, sealed bytes) replays unchanged, and stays unchanged once the
    next user message moves its turn out of the in-flight loop, so the replayed prefix stays cacheable."""
    reasoning = [{"reasoningContent": {"reasoningText": {"text": "exact thought", "signature": "exact-sig"}}},
                 {"reasoningContent": {"redactedContent": b"\x00sealed\xff"}}]
    transport = BedrockTransport()
    transport.build_kwargs(model=GPT, messages=[{"role": "user", "content": "Q"}])
    data = dict(transport.normalize_response({"output": {"message": {"role": "assistant", "content": [
        *copy.deepcopy(reasoning), {"text": "A"}]}}, "stopReason": "end_turn", "usage": {}}).provider_data or {})
    if reloaded:
        data.pop("bedrock_content_blocks")
    history = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", **data}]
    in_loop = transport.build_kwargs(model=GPT, messages=history)["messages"][1]["content"]
    later = transport.build_kwargs(model=GPT, messages=[*history, {"role": "user", "content": "next"}])
    assert later["messages"][1]["content"] == in_loop
    assert [b for b in in_loop if "reasoningContent" in b] == reasoning


def _handoff(k):
    return f"{SUMMARY_PREFIX} summary {k}\n\n{_SUMMARY_END_MARKER}"


def _reload(history):
    """A state.db round trip: the live-only sidecar and the summary metadata key are gone."""
    return [{k: v for k, v in r.items() if k not in ("bedrock_content_blocks", "_compressed_summary")} for r in history]


def _tool_turn_reasoning(wire):
    """toolUseId -> reasoning kinds of the wire assistant message that carries it."""
    return {b["toolUse"]["toolUseId"]: [next(iter(r["reasoningContent"])) for r in m["content"] if "reasoningContent" in r]
            for m in wire["messages"] if m["role"] == "assistant" for b in m["content"] if "toolUse" in b}


def _replay(model, history, *, reloaded):
    history = _reload(history) if reloaded else history
    before = copy.deepcopy(history)
    reasoning = _tool_turn_reasoning(BedrockTransport().build_kwargs(model=model, messages=history))
    assert history == before
    return reasoning


_KINDS = ["reasoningText", "redactedContent"]


def _then(history, tool_id, *, model=GPT, tool=True):
    """*history* plus one tool turn ``model`` mints answering it (and its result)."""
    turn = _bedrock_turn(model, tool_id, tool_id, reloaded=False, context=copy.deepcopy(history))
    return [*history, turn, *([{"role": "tool", "tool_call_id": tool_id, "content": "ok"}] if tool else [])]


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("injected", [steer_user_row("check the tests first"), {"role": "user", "content": "continue"}])
def test_compacted_gpt_keeps_post_handoff_reasoning_past_mid_turn_user_rows(injected, reloaded):
    """A steer, restated request, todo snapshot or continuation nudge after a tool result does not open a turn,
    and a turn minted after the handoff reasoned over the current prefix: GPT gets both blocks back for the
    completed post-handoff turn and the open one, through the next user rows (#179285 review)."""
    history = _then([{"role": "user", "content": _handoff(1), "_compressed_summary": True},
                     {"role": "user", "content": "Q2"}], "call_a")
    history = _then([*history, {"role": "assistant", "content": "A2"}, {"role": "user", "content": "Q3"}], "call_b")
    assert _replay(GPT, [*history, injected], reloaded=reloaded) == {"call_a": _KINDS, "call_b": _KINDS}
    assert _replay(GPT, [*history, injected, {"role": "assistant", "content": "A3"}, {"role": "user", "content": "Q4"}],
                   reloaded=reloaded) == {"call_a": _KINDS, "call_b": _KINDS}


@pytest.mark.parametrize("reloaded", [False, True])
def test_mid_loop_compaction_drops_pre_handoff_reasoning_inside_the_open_loop(reloaded):
    """Compaction inside a tool loop can leave the handoff, with the restated request merged in, as the last user
    row: the surviving pre-handoff call sits after it but was sealed over the old prefix, so it replays without
    reasoning; the call minted after the handoff keeps both blocks."""
    pre = _then(_then([{"role": "user", "content": "Q1"}], "call_1"), "call_2")
    carrier = {"role": "user", "content": _handoff(1) + "\n\nQ1", "_compressed_summary": True}
    history = _then([carrier, *pre[-2:]], "call_3")
    assert _replay(GPT, history, reloaded=reloaded) == {"call_2": [], "call_3": _KINDS}
    assert _replay(GPT, pre, reloaded=reloaded) == {"call_1": _KINDS, "call_2": _KINDS}  # no handoff: unchanged


@pytest.mark.parametrize("reloaded", [False, True])
def test_second_compaction_drops_reasoning_minted_under_the_first(reloaded):
    first = _then([{"role": "user", "content": _handoff(1)}, {"role": "user", "content": "Q2"}], "call_a")
    assert _replay(GPT, first, reloaded=reloaded) == {"call_a": _KINDS}
    second = _then([{"role": "user", "content": _handoff(2)}, *first[-2:], {"role": "user", "content": "Q3"}], "call_b")
    assert _replay(GPT, second, reloaded=reloaded) == {"call_a": [], "call_b": _KINDS}
    # a compaction that keeps the older carrier (protected head) still invalidates what was minted before it
    kept = _then([*first, {"role": "user", "content": _handoff(2)}, {"role": "user", "content": "Q3"}], "call_b")
    assert _replay(GPT, kept, reloaded=reloaded) == {"call_a": [], "call_b": _KINDS}


@pytest.mark.parametrize("role", ["tool", "assistant"])
def test_summary_merged_into_a_tool_or_assistant_row_is_a_handoff(role):
    """Every carrier ``is_compaction_summary_message`` recognizes counts, a tool row included."""
    pre = _then([{"role": "user", "content": "Q1"}], "call_1")
    # the shape ``_merge_summary_into_tail_row`` writes when no standalone role alternates
    carrier = {"role": role, "content": (_MERGED_PRIOR_CONTEXT_HEADER + "\nkept output\n\n" + _MERGED_SUMMARY_DELIMITER
                                         + "\n\n" + _handoff(1))}
    if role == "tool":
        carrier["tool_call_id"] = "call_1"
        pre = pre[:-1]
    history = _then([*pre, carrier, {"role": "user", "content": "Q2"}], "call_2")
    assert _replay(GPT, history, reloaded=False) == {"call_1": [], "call_2": _KINDS}


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("model", [OPUS, "deepseek.r1-v1:0", "qwen.qwen3-235b-a22b-2507-v1:0"])
def test_compaction_leaves_other_replay_policies_unchanged(model, reloaded):
    """Control: only the issuer policy reacts to a handoff; signed, strip and unsigned replay is unchanged, and
    their stamps carry no handoff."""
    history = _session(model, reloaded=reloaded)
    original = BedrockTransport().build_kwargs(model=model, messages=history)
    history[0]["_compressed_summary"] = True
    assert BedrockTransport().build_kwargs(model=model, messages=history) == original
    history[0]["content"] = _handoff(1)
    turn = _bedrock_turn(model, "t", "call_9", reloaded=reloaded, context=history)
    assert all(set(d) <= {"type", "model"} for d in turn["reasoning_details"] if d.get("type") == "bedrock.native_assistant")
    assert _tool_turn_reasoning(BedrockTransport().build_kwargs(model=model, messages=history)) == \
        _tool_turn_reasoning(original)


_text = st.text(st.characters(blacklist_categories=("Cs",)), max_size=40)


@given(summary=_text, other=_text, live=_text, flagged=st.booleans())
def test_handoff_id_digests_the_handoff_text_alone(summary, other, live, flagged):
    """The identity ignores text merged after the handoff (restated request, steer) and the metadata key a reload
    drops, survives a merge into an earlier row, and changes with the summary."""
    text = f"{SUMMARY_PREFIX}{summary}\n\n{_SUMMARY_END_MARKER}"
    plain = compaction_handoff_id([{"role": "user", "content": text}])
    assert plain is not None
    assert compaction_handoff_id([{"role": "user", "content": text + "\n\n" + live, "_compressed_summary": flagged},
                                  {"role": "assistant", "content": "A"}]) == plain
    assert compaction_handoff_id([{"role": "assistant", "content": "A\n\n" + _MERGED_SUMMARY_DELIMITER + "\n\n" + text}]) == plain
    assert (compaction_handoff_id([{"role": "user", "content": f"{SUMMARY_PREFIX}{other}\n\n{_SUMMARY_END_MARKER}"}])
            == plain) == (other == summary)
    assert compaction_handoff_id([{"role": "user", "content": live}, {"role": "assistant", "content": "x"}]) is None
    second = {"role": "user", "content": _handoff(2)}
    assume(second["content"] != text)
    both = compaction_handoff_id([{"role": "user", "content": text}, second])
    assert both not in (plain, compaction_handoff_id([second]))
    assert both != compaction_handoff_id([second, {"role": "user", "content": text}])


_UNSIGNED = "qwen.qwen3-235b-a22b-2507-v1:0"
_MODELS = (GPT, OPUS, "deepseek.r1-v1:0", _UNSIGNED)
_STAMP = "bedrock.native_assistant"
_MINTERS = (GPT, GPT, GPT, *_MODELS[1:])  # mostly GPT, the policy under test


def _without_handoff_stamps(history):
    return [{**r, "reasoning_details": [{k: v for k, v in d.items() if k != "handoff"} if d.get("type") == _STAMP else d
                                        for d in r["reasoning_details"]]} if r.get("reasoning_details") else r
            for r in history]


def _without_reasoning_blocks(wire):
    return [{**m, "content": [b for b in m["content"] if "reasoningContent" not in b]} for m in wire["messages"]]


def _play_user(draw, state, step):
    state["rows"].append({"role": "user", "content": f"Q{step}"})


def _play_call(draw, state, step):
    model, tool_id = draw(st.sampled_from(_MINTERS)), f"call_{step}"
    state["rows"] = _then(state["rows"], tool_id, model=model)
    state["minted"][tool_id] = (model, state["epoch"])


def _play_answer(draw, state, step):
    state["rows"].append({"role": "assistant", "content": f"A{step}"})


def _play_inject(draw, state, step):
    state["rows"].append(draw(st.sampled_from([steer_user_row("look again"), {"role": "user", "content": "continue"}])))


def _play_compact(draw, state, step):
    """Keep a tail (it may hold an older carrier) behind a handoff carried standalone, merged into the next
    user row, or by an assistant row."""
    rows, epoch = state["rows"], state["epoch"] + 1
    tail = rows[len(rows) - draw(st.integers(0, len(rows))):]
    carrier = {"role": "user", "content": _handoff(epoch), "_compressed_summary": draw(st.booleans())}
    form = draw(st.sampled_from(["standalone", "merged", "assistant"]))
    if form == "merged" and tail and tail[0]["role"] == "user" and isinstance(tail[0]["content"], str):
        rows = [{**tail[0], "content": _handoff(epoch) + "\n\n" + tail[0]["content"]}, *tail[1:]]
    else:
        rows = [{**carrier, "role": "assistant"} if form == "assistant" else carrier, *tail]
    kept = {r["tool_calls"][0]["id"] for r in rows if r.get("tool_calls")}
    state.update(rows=rows, epoch=epoch, minted={k: v for k, v in state["minted"].items() if k in kept})


_PLAY = {"user": _play_user, "call": _play_call, "answer": _play_answer, "inject": _play_inject, "compact": _play_compact}


@st.composite
def _sessions(draw) -> tuple[list[dict], dict[str, tuple[str, int]], int]:
    """A session played through the real transport: user turns, tool calls minted by any model answering the
    history so far, answers, mid-turn user rows (steer, nudge) and compactions. Returns the history, each
    call's (minter, compaction epoch it was minted under) and the last epoch (0 = never compacted)."""
    state = {"rows": [{"role": "user", "content": "Q0"}], "minted": {}, "epoch": 0}
    for step in range(draw(st.integers(1, 12))):
        _PLAY[draw(st.sampled_from(["user", "call", "call", "answer", "inject", "compact"]))](draw, state, step)
    return state["rows"], state["minted"], state["epoch"]


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(case=_sessions(), target=st.sampled_from(_MINTERS), reloaded=st.booleans())
def test_compaction_handoff_property(case, target, reloaded):
    """Property over played sessions, minting and answering models, carrier forms and reloads:
    - GPT gets reasoning back only for its own turns minted since the last compaction (any own turn when the
      session never compacted), whatever user rows follow them and wherever they sit;
    - a handoff changes nothing but reasoning, and nothing at all for signed, strip and unsigned models;
    - stored history is never changed, and every tool call reaches the wire in order."""
    rows, minted, epoch = case
    history = _reload(rows) if reloaded else rows
    before = copy.deepcopy(history)
    transport = BedrockTransport()
    wire = transport.build_kwargs(model=target, messages=history)
    assert history == before
    reasoning = _tool_turn_reasoning(wire)
    assert list(reasoning) == list(minted)
    blind = transport.build_kwargs(model=target, messages=_without_handoff_stamps(history))
    if target == GPT:
        assert reasoning == {i: _KINDS if m == GPT and (epoch == 0 or e == epoch) else []
                             for i, (m, e) in minted.items()}
        assert _without_reasoning_blocks(wire) == _without_reasoning_blocks(blind)
    else:
        assert wire == blind


def test_claude_minted_reasoning_still_replays_to_claude():
    """Control: the gate is per issuer family, so Claude-to-Claude replay (signed thinking and redacted
    blobs) stays verbatim, as Bedrock requires for Claude."""
    history = _session("global.anthropic.claude-sonnet-5-5", reloaded=False)
    kwargs = BedrockTransport().build_kwargs(model=OPUS, messages=history)
    assert _replayed_reasoning(kwargs) == [["reasoningText", "redactedContent"]] * 2


def test_reasoning_gpt_replays_no_unstamped_reasoning_mid_loop():
    """The AnthropicBedrock path stamps nothing, so a Claude → GPT fallback inside Claude's tool loop must
    still drop Claude's thinking from the in-flight turn, not replay it as readable reasoningText."""
    kwargs = BedrockTransport().build_kwargs(model=GPT, messages=_history())
    assert "reasoningContent" not in repr(kwargs["messages"])
