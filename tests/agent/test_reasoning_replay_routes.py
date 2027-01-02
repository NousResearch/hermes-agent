"""Stored reasoning is replayed to every chat-completions route that can read it, on the
carriers that route reads; strict schemas never receive a reasoning key; a bare model name
whose vendor aliases the carriers together takes exactly ``reasoning_content`` wherever it is
served; a route that still rejects one is learned per (provider, host, model) and stripped on
a single retry."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

from agent.message_sanitization import (
    apply_reasoning_content_policy, reapply_reasoning_echo, reasoning_replay_route, rejected_reasoning_carriers,
    rejected_reasoning_fields,
)
from agent.transports.chat_completions import ChatCompletionsTransport

_DETAILS = [{"type": "reasoning.text", "text": "thought"}]
_TURN = {"role": "assistant", "content": "", "reasoning": "thought", "reasoning_content": "thought",
         "reasoning_details": _DETAILS,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"},
                         "extra_content": {"google": {"thought_signature": "sig"}}}]}
_BARE = {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function",
                                                             "function": {"name": "t", "arguments": "{}"}}]}


def _wire(provider, base_url, model="m", rejected=()):
    route = reasoning_replay_route("chat_completions", provider, model, base_url, rejected=rejected)
    out = []
    for source in (_TURN, _BARE):
        api_msg = deepcopy(source)
        apply_reasoning_content_policy(source, api_msg, route.pad, route.carriers)
        out.append(api_msg)
    return ChatCompletionsTransport().convert_messages(out, model=model, base_url=base_url, provider=provider)


@pytest.mark.parametrize("provider,base_url,model,expected", [
    # strict schemas: nothing, not even the must-echo pad (#45655, #70233)
    # (native Mistral reads the reasoning as a ThinkChunk in content, not as a key)
    ("mistral", "https://api.mistral.ai/v1", "deepseek-r1", set()),
    ("custom", "https://api.mistral.ai/openai/v1", "mistral-large-4", {"reasoning_content"}),
    ("mistral", "https://llm-proxy.example.com/v1", "mistral-large-4", set()),
    ("mistral", "http://localhost:4000/openai/v1", "mistral-large-4", {"reasoning_content"}),
    ("custom", "api.mistral.ai/openai/v1", "mistral-large-4", {"reasoning_content"}),
    ("custom", "https://api.groq.com/openai/v1", "m", set()),
    ("custom", "https://api.cerebras.ai/v1", "m", set()),
    ("fireworks", "https://api.fireworks.ai/inference/v1", "m", {"reasoning_content"}),
    # OpenRouter-format gateways, incl. the Portal (#118182 does not reproduce). A namespaced
    # official model id is NOT hijacked by the bare-alias strict list, even when its tail matches.
    ("nous", "https://inference-api.nousresearch.com/v1", "z-ai/glm-5.3",
     {"reasoning_content", "reasoning", "reasoning_details"}),
    # Vendor schemas that alias reasoning onto reasoning_content 400 on the duplicate field;
    # they ride custom rows and private relays under any host (NVIDIA, SenseNova behind new-api).
    ("custom", "https://ai.example-relay.com/v1", "sensenova-chat-pro", {"reasoning_content"}),
    ("custom", "https://integrate.api.nvidia.com/v1", "glm-5.3-flash", {"reasoning_content"}),
    ("custom", "https://integrate.api.nvidia.com/v1", "nemotron-3-ultra-450b", {"reasoning_content"}),
    # The namespaced form of a listed alias rides its route untouched; a sibling model served
    # by the same gateway keeps the carriers its route reads.
    ("custom", "https://integrate.api.nvidia.com/v1", "z-ai/glm-5.3-flash", {"reasoning_content", "reasoning"}),
    ("custom", "https://integrate.api.nvidia.com/v1", "moonshotai/kimi-k2", {"reasoning_content", "reasoning"}),
    ("kilocode", "https://api.kilo.ai/api/gateway", "m", {"reasoning_content", "reasoning", "reasoning_details"}),
    ("novita", "https://api.novita.ai/openai/v1", "m", {"reasoning_content", "reasoning_details"}),
    ("ollama-cloud", "https://ollama.com/v1", "m", {"reasoning_content", "reasoning"}),
    ("custom", "http://127.0.0.1:8080/v1", "m", {"reasoning_content", "reasoning"}),
    # everyone else: the de-facto standard alias
    ("zai", "https://api.z.ai/api/paas/v4", "glm-5.3", {"reasoning_content"}),
    ("openai-api", "https://api.openai.com/v1", "gpt-5", {"reasoning_content"}),
    # a remote gateway named under `providers:` resolves to "custom"; local-engine carriers would
    # send the `reasoning` alias next to `reasoning_content` -> 400 duplicate field (#136486)
    ("custom", "https://api.inference.wandb.ai/v1", "m", {"reasoning_content"}),
])
def test_each_route_gets_exactly_the_carriers_it_reads(provider, base_url, model, expected):
    turn, bare = _wire(provider, base_url, model)
    assert {k for k in ("reasoning_content", "reasoning", "reasoning_details") if k in turn} == expected
    if "reasoning_content" in expected:
        assert turn["reasoning_content"] == "thought"
    assert "extra_content" not in turn["tool_calls"][0]  # Gemini routes only
    # A reasoning-less turn is never padded outside the must-echo tier.
    assert "reasoning_content" not in bare
    assert _TURN["reasoning_details"] is _DETAILS and "reasoning" in _TURN  # history untouched


_THINK_CHUNK = {"type": "thinking", "thinking": [{"type": "text", "text": "thought"}]}


def test_native_mistral_replays_reasoning_as_a_leading_think_chunk():
    turn, bare = _wire("custom", "https://api.mistral.ai/v1", "mistral-large-4")
    assert turn["content"] == [_THINK_CHUNK]
    assert turn["tool_calls"][0]["function"]["name"] == "t"
    assert bare["content"] == ""  # no reasoning, no chunk
    answer = {"role": "assistant", "content": "ORBIT-8237", "reasoning_content": "thought"}
    [wired] = ChatCompletionsTransport().convert_messages([answer], model="m", base_url="https://api.mistral.ai/v1")
    assert wired == {"role": "assistant", "content": [_THINK_CHUNK, {"type": "text", "text": "ORBIT-8237"}]}
    assert answer["reasoning_content"] == "thought"  # history untouched
    proxied, _ = _wire("mistral", "https://llm-proxy.example.com/v1", "mistral-large-4")
    assert proxied["content"] == [_THINK_CHUNK]  # the mistral provider row, whatever the host


def test_must_echo_pads_and_aliased_gemini_keeps_its_signature():
    _, bare = _wire("deepseek", "https://api.deepseek.com/v1", "deepseek-v4-flash")
    assert bare["reasoning_content"] == " "  # DeepSeek 400s without it; "" is rejected too
    # Reflection Beam 400s on a reasoning-less turn on every host (OpenRouter probe: missing/"" 400, " " 200).
    for provider, base_url, model in (("openrouter", "https://openrouter.ai/api/v1", "reflection/beam-1.0-501b-a23b"),
                                      ("custom", "https://api.reflection.ai/openai/v1", "Beam-1.0-501B-A23B")):
        assert _wire(provider, base_url, model)[1]["reasoning_content"] == " "
    gemini_alias, _ = _wire("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "my-alias")
    assert gemini_alias["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig"}}


def test_model_strict_narrows_the_set_but_keeps_the_must_echo_pad():
    """A model-strict name that also falls in the must-echo tier keeps the pad: strict selects
    WHICH carrier is replayed, it never withholds the field DeepSeek-class hosts demand back."""
    turn, bare = _wire("custom", "https://integrate.api.nvidia.com/v1", "deepseek-v4.1-flash")
    assert turn["reasoning_content"] == "thought"
    assert "reasoning" not in turn and "reasoning_details" not in turn
    assert bare["reasoning_content"] == " "


class _Rejection(Exception):
    status_code = 400

    def __init__(self, body):
        super().__init__(body)
        self.body = body


def _agent(model, db=None):
    return SimpleNamespace(
        provider="nous", model=model, base_url="https://inference-api.nousresearch.com/v1",
        api_mode="chat_completions", _force_ascii_payload=False, _image_rejecting_models=set(),
        log_prefix="", _vprint=lambda *a, **k: None, session_id="s1" if db else None, _session_db=db,
        persistence=db,
    )


def _recover(agent, body, sent):
    from agent.turn_recovery import recover_before_classification

    return recover_before_classification(
        agent, _Rejection(body), messages=[], api_messages=sent,
        api_kwargs={"messages": sent}, active_system_prompt="",
    )[0]


def test_named_field_rejection_strips_once_per_model_and_never_loops(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s1", "cli", model="z-ai/glm-5.3-flash:US")
    lane = _agent("z-ai/glm-5.3-flash:US", db)
    sent = [{"role": "user", "content": "hi"}, deepcopy(_TURN)]
    sent[1].pop("tool_calls")
    body = "Extra inputs are not permitted, field: 'messages[1].reasoning_details'"
    # A generic upstream error (content filter behind "Provider returned error") is not a rejection.
    assert _recover(lane, "Provider returned error", sent) is False
    assert not rejected_reasoning_carriers(lane)

    assert _recover(lane, body, sent) is True
    rejected = lane._reasoning_rejecting_routes[("nous", "inference-api.nousresearch.com", "z-ai/glm-5.3-flash:US")]
    assert rejected == {"reasoning", "reasoning_details"}
    # The retry re-shapes the same api_messages for the narrowed route: reasoning_content survives.
    route = reasoning_replay_route("chat_completions", "nous", lane.model, lane.base_url, rejected=rejected)
    reapply_reasoning_echo(sent, route.pad, route.carriers)
    assert sent[1]["reasoning_content"] == "thought"
    assert "reasoning" not in sent[1] and "reasoning_details" not in sent[1]
    # Same rejection again: nothing new to strip -> normal error path, no loop.
    assert _recover(lane, body, [{"role": "assistant", "reasoning_details": _DETAILS}]) is False
    # A resumed process (fresh agent, same session) never re-learns it with another 400.
    assert rejected_reasoning_carriers(_agent(lane.model, db)) == {"reasoning", "reasoning_details"}
    # A sibling model on the same gateway keeps every carrier.
    sibling = reasoning_replay_route("chat_completions", "nous", "moonshotai/kimi-k3", lane.base_url)
    assert "reasoning_details" in sibling.carriers


def test_a_rejection_is_stored_and_reloaded_through_the_writer_handle(tmp_path):
    import persistence_assembly

    db = storage_handle(tmp_path)
    seed_session(db, "s1", "cli", model="z-ai/glm-5.3-flash:US")
    sent = [{"role": "user", "content": "hi"}, deepcopy(_TURN)]
    sent[1].pop("tool_calls")
    body = "Extra inputs are not permitted, field: 'messages[1].reasoning_details'"

    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=tmp_path)) as handle:
        lane = _agent("z-ai/glm-5.3-flash:US", db)
        lane.persistence = handle
        assert _recover(lane, body, sent) is True
        resumed = _agent(lane.model, db)
        resumed.persistence = handle
        assert rejected_reasoning_carriers(resumed) == {"reasoning", "reasoning_details"}

    assert db.sessions.get_model_config_value("s1", "reasoning_rejected_carriers") == [
        ["nous", "inference-api.nousresearch.com", "z-ai/glm-5.3-flash:US", ["reasoning", "reasoning_details"]]]


def test_route_shaping_keeps_private_native_carrier_for_the_transport():
    """A resumed Gemini/Copilot row carries its signature only as a private reasoning_details record;
    route shaping must leave it for ``shape_wire_carriers`` even on routes that never read the array."""
    from agent.message_sanitization import apply_reasoning_content_policy, reasoning_replay_route
    from agent.reasoning_carriers import CARRIER_TYPE, shape_wire_carriers

    base = "https://generativelanguage.googleapis.com/v1beta/openai"
    record = {"type": CARRIER_TYPE, "extra_content": {"google": {"thought_signature": "SIG"}}}
    row = {"role": "assistant", "content": "391", "reasoning_details": [{"type": "reasoning.text", "text": "t"}, record]}
    route = reasoning_replay_route("chat_completions", "gemini", "gemini-3.5-pro", base)
    api = dict(row)
    apply_reasoning_content_policy(row, api, route.pad, route.carriers)
    wire = shape_wire_carriers([api], model="gemini-3.5-pro", base_url=base)[0]
    assert wire["extra_content"] == record["extra_content"]
    assert "reasoning_details" not in wire


def test_value_complaint_never_strips_reasoning_content_from_a_must_echo_route():
    from types import SimpleNamespace
    from agent.message_sanitization import record_reasoning_field_rejection

    agent = SimpleNamespace(provider="deepseek", model="deepseek-v4-flash", base_url="https://api.deepseek.com/v1",
                            api_mode="chat_completions", _reasoning_rejecting_routes={}, session_id=None)
    sent = [{"role": "assistant", "content": "", "reasoning_content": " ", "tool_calls": [{"id": "c"}]}]
    for body in ("reasoning_content is not allowed to be empty",
                 "Extra inputs are not permitted, field: 'messages[1].reasoning_content'"):
        assert record_reasoning_field_rejection(agent, body, sent) == frozenset()
    assert agent._reasoning_rejecting_routes == {}


@pytest.mark.parametrize("provider,model,base_url,expected_pad", [
    # must-echo family (mimo): the learned strip keeps the echoed field and the pad.
    ("custom", "mimo-v2.6-pro", "https://api.example-relay.test/v1", True),
    # a plain vLLM-style custom route does NOT must-echo; the strip must still keep
    # reasoning_content there — a duplicate-field error means the schema READS it.
    ("custom", "qwen3-32b", "http://vllm.local/v1", False),
])
def test_duplicate_field_rejection_strips_the_alias_and_keeps_reasoning_content(
        provider, model, base_url, expected_pad):
    """A schema that treats ``reasoning`` as an alias of ``reasoning_content`` rejects a replayed message
    that carries both with ``duplicate field `reasoning_content``` (serde alias collision). The learned
    strip must drop the alias carrier and keep ``reasoning_content`` (the field the schema reads) on
    every route; an identical repeat must not retry."""
    from types import SimpleNamespace
    from agent.message_sanitization import record_reasoning_field_rejection

    agent = SimpleNamespace(provider=provider, model=model, base_url=base_url,
                            api_mode="chat_completions", _reasoning_rejecting_routes={}, session_id=None)
    sent = [{"role": "assistant", "content": "", "reasoning": "thought", "reasoning_content": "thought"}]
    body = ("litellm.BadRequestError: OpenAIException - Invalid JSON data: Failed to deserialize the JSON body "
            "into the target type: messages[0]: duplicate field `reasoning_content`")
    assert record_reasoning_field_rejection(agent, body, sent) == frozenset({"reasoning"})
    # The re-shaped route keeps only the carrier the schema reads, still padded for must-echo routes.
    route = reasoning_replay_route("chat_completions", agent.provider, agent.model, agent.base_url,
                                   rejected=rejected_reasoning_carriers(agent))
    assert route.carriers == {"reasoning_content"}
    assert route.pad is expected_pad
    assert record_reasoning_field_rejection(agent, body, sent) == frozenset()  # already learned -> no loop


def test_single_reasoning_field_error_learns_only_the_replayed_alias():
    """Flint's keyless alias-collision rejection needs the same one-retry recovery (#136486)."""
    gw = _agent("flint")
    gw.provider, gw.base_url = "custom", "http://127.0.0.1:11500/v1"
    sent = [{"role": "assistant", "content": "", "reasoning_content": "thought", "reasoning": "thought"}]
    body = '{"error": "Use one reasoning field per message"}'

    assert _recover(gw, body, sent) is True
    assert rejected_reasoning_carriers(gw) == frozenset({"reasoning"})
    assert _recover(gw, body, sent) is False  # the identical rejection cannot re-trigger recovery
    route = reasoning_replay_route("chat_completions", gw.provider, gw.model, gw.base_url,
                                   rejected=rejected_reasoning_carriers(gw))
    reapply_reasoning_echo(sent, route.pad, route.carriers)
    assert sent[0]["reasoning_content"] == "thought" and "reasoning" not in sent[0]

    # A single-carrier message cannot cause the alias collision; don't learn from it.
    solo = _agent("flint")
    solo.provider, solo.base_url = "custom", "http://127.0.0.1:11500/v1"
    assert _recover(solo, body, [{"role": "assistant", "reasoning_content": "thought"}]) is False
    assert not rejected_reasoning_carriers(solo)


_PAIR = {"role": "assistant", "content": "", "reasoning": "t", "reasoning_content": "t"}
_SERDE = "Failed to deserialize the JSON body into the target type: "


@pytest.mark.parametrize("body,sent,expected", [
    # serde names whichever spelling its struct declares, with or without the message path (#136486)
    (_SERDE + "duplicate field `reasoning_content` at line 1 column 259", [_PAIR], {"reasoning"}),
    (_SERDE + "duplicate field `reasoning` at line 1 column 259", [_PAIR], {"reasoning"}),
    (_SERDE + "messages[2]: duplicate field 'reasoning' at line 1 column 845", [_PAIR], {"reasoning"}),
    # reasoning_details is its own serde field, not the alias: a named collision keeps it
    (_SERDE + "messages[2]: duplicate field `reasoning_content`",
     [{**_PAIR, "reasoning_details": _DETAILS}], {"reasoning"}),
    # ...and with no `reasoning` next to reasoning_content there is no named collision to undo
    (_SERDE + "duplicate field `reasoning`",
     [{"role": "assistant", "reasoning_content": "t", "reasoning_details": _DETAILS}], set()),
    # rec rejects ANY second carrier, so the keyless wording drops details too
    ('{"error": "Use one reasoning field per message"}',
     [{"role": "assistant", "reasoning_content": "t", "reasoning_details": _DETAILS}], {"reasoning_details"}),
    # only aliases that rode next to reasoning_content in ONE message collide
    ('{"error": "Use one reasoning field per message"}',
     [{"role": "assistant", "reasoning_content": "t"}, {"role": "assistant", "reasoning": "t"}], set()),
    # nothing left to drop: a route that sends only reasoning_content learns nothing (no retry)
    (_SERDE + "messages[0]: duplicate field `reasoning_content`", [{"role": "assistant", "reasoning_content": "t"}], set()),
    # the duplicate is not a carrier; reasoning is only mentioned in passing
    ("messages[1]: duplicate field `content`, reasoning is fine", [_PAIR], set()),
    ("messages[2]: duplicate field `x`, reasoning ok", [_PAIR], set()),
])
def test_alias_collision_keeps_reasoning_content_and_drops_only_colliding_aliases(body, sent, expected):
    assert rejected_reasoning_fields(body, sent) == frozenset(expected)
