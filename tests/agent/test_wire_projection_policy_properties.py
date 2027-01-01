"""Hypothesis properties for ``WireProjectionPolicy``, the typed route facts
``project_wire_messages``' closing passes read.

The policy only holds real bools (``1``/``0``/``None``/strings are rejected, never coerced), refuses
Codex-wire facts on a cross-protocol wire, is frozen and slotted, and ``for_agent`` derives exactly
what the passes used to re-read from the live agent. Under arbitrary valid policies and generated
histories the projection is deterministic and never writes through into the transcript or the
agent's prefills; the default (``policy=None``) is byte-identical to an explicit ``for_agent``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.codex_headers import replays_arguments_as_written
from agent.delegation_context import delegated_child_context
from agent.turn_request_assembly import WireProjectionPolicy, project_wire_messages
from run_agent import AIAgent

_SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_PROJECT_SETTINGS = settings(
    max_examples=60, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
_PROMPT = "You are Hermes."
_FLAGS = tuple(f.name for f in dataclasses.fields(WireProjectionPolicy))

# (base_url, provider, model): a chat-completions route, the official Codex route (arguments go
# back as written) and a custom Responses route (Responses wire, arguments canonicalized).
_ROUTES = {
    "chat": ("https://api.groq.com/openai/v1", "custom", "m"),
    "codex": ("https://chatgpt.com/backend-api/codex", "openai-codex", "gpt-5.5"),
    "responses": ("https://example.invalid/v1", "custom", "gpt-5.5"),
}


@pytest.fixture(scope="module")
def agents(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HERMES_HOME", str(tmp_path_factory.mktemp("hermes_home")))
        built = {}
        for name, (base_url, provider, model) in _ROUTES.items():
            agent = AIAgent(api_key="k", base_url=base_url, provider=provider, model=model, quiet_mode=True,
                            skip_context_files=True, skip_memory=True)
            if name == "responses":
                agent.api_mode = "codex_responses"
            agent._cached_system_prompt = _PROMPT
            agent._current_turn_timestamp = time.time()
            built[name] = agent
        assert built["chat"].api_mode != "codex_responses"
        assert built["codex"].api_mode == "codex_responses" and replays_arguments_as_written(built["codex"])
        assert not replays_arguments_as_written(built["responses"])
        yield built


# ---------------------------------------------------------------- strategies

_NON_BOOL = st.one_of(
    st.none(), st.integers(), st.floats(allow_nan=False), st.text(max_size=4),
    st.lists(st.booleans(), max_size=2), st.sampled_from([0, 1, "True", "", b"1"]),
)


@st.composite
def valid_policies(draw):
    cross = draw(st.booleans())
    return WireProjectionPolicy(
        cross_protocol=cross,
        as_written=False if cross else draw(st.booleans()),
        mark_delegated_brief=False if cross else draw(st.booleans()),
        keep_tool_images=draw(st.booleans()),
        strip_whitespace=draw(st.booleans()),
        shorten_attachment_notes=draw(st.booleans()),
    )


_WORD = st.text(alphabet="abc xyz\u00e9", min_size=1, max_size=12).filter(lambda s: s.strip())
_PADDED = st.builds(lambda pre, word, post: pre + word + post,
                    st.sampled_from(["", " ", "\n", "  \t"]), _WORD, st.sampled_from(["", " ", "\n\n"]))
_ARGS = st.dictionaries(st.sampled_from(["b", "a", "cmd", "z"]), st.one_of(st.integers(), _WORD), max_size=3)


@st.composite
def histories(draw):
    """Transcripts: users, plain/tool-calling/Codex-reasoning assistants, matching tool results."""
    rows: list[dict] = [{"role": "user", "content": draw(_PADDED)}]
    for n in range(draw(st.integers(min_value=0, max_value=6))):
        kind = draw(st.sampled_from(["user", "assistant", "tools", "codex"]))
        if kind == "user":
            rows.append({"role": "user", "content": draw(_PADDED)})
        elif kind == "assistant":
            rows.append({"role": "assistant", "content": draw(_PADDED)})
        elif kind == "codex":
            rows.append({"role": "assistant", "content": draw(_PADDED), "codex_reasoning_items": [
                {"type": "reasoning", "id": f"rs_{n}", "encrypted_content": "enc"}]})
        else:
            calls = [
                {"id": f"call_{n}_{i}", "type": "function",
                 "function": {"name": "terminal", "arguments": json.dumps(draw(_ARGS), indent=draw(st.sampled_from([None, 1])))}}
                for i in range(draw(st.integers(min_value=1, max_value=2)))
            ]
            rows.append({"role": "assistant", "content": "", "tool_calls": calls})
            rows.extend({"role": "tool", "tool_call_id": c["id"], "content": draw(_PADDED)} for c in calls)
    if rows[-1]["role"] != "user":
        rows.append({"role": "user", "content": draw(_PADDED)})
    return rows


_PREFILLS = st.lists(
    st.builds(lambda role, text: {"role": role, "content": [{"type": "text", "text": text}]},
              st.sampled_from(["user", "assistant"]), _PADDED),
    max_size=2,
)


def _project(agent, history, policy=None, **kwargs):
    rows, system = project_wire_messages(
        agent, history, current_turn_user_idx=len(history) - 1, ext_prefetch_cache="", plugin_user_context="",
        active_system_prompt=_PROMPT, policy=policy, **kwargs,
    )
    return rows, system


# ---------------------------------------------------------------- strict construction


@_SETTINGS
@given(policy=valid_policies())
def test_valid_policies_hold_exactly_the_given_bools(policy):
    rebuilt = WireProjectionPolicy(**{name: getattr(policy, name) for name in _FLAGS})
    assert rebuilt == policy and hash(rebuilt) == hash(policy)
    assert all(type(getattr(policy, name)) is bool for name in _FLAGS)


@_SETTINGS
@given(policy=valid_policies(), field=st.sampled_from(_FLAGS), junk=_NON_BOOL)
def test_non_bool_flags_are_rejected_never_coerced(policy, field, junk):
    """``1``/``0`` (bool-as-int), ``None``, strings and containers are refused for every flag."""
    with pytest.raises(TypeError, match=field):
        dataclasses.replace(policy, **{field: junk})


@_SETTINGS
@given(policy=valid_policies(), codex_fact=st.sampled_from(["as_written", "mark_delegated_brief"]))
def test_codex_wire_facts_are_refused_on_a_cross_protocol_wire(policy, codex_fact):
    with pytest.raises(ValueError):
        dataclasses.replace(policy, cross_protocol=True, **{codex_fact: True})


def test_route_flags_have_no_defaults():
    with pytest.raises(TypeError):
        WireProjectionPolicy()  # type: ignore[call-arg]
    defaults = WireProjectionPolicy(cross_protocol=True, as_written=False, mark_delegated_brief=False)
    assert (defaults.keep_tool_images, defaults.strip_whitespace, defaults.shorten_attachment_notes) == (False, True, True)


# ---------------------------------------------------------------- immutability


@_SETTINGS
@given(policy=valid_policies(), field=st.sampled_from(_FLAGS), value=st.booleans())
def test_policy_is_frozen_and_slotted(policy, field, value):
    before = dataclasses.astuple(policy)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(policy, field, value)
    with pytest.raises(dataclasses.FrozenInstanceError):
        delattr(policy, field)
    with pytest.raises((AttributeError, TypeError)):
        policy.extra = value  # type: ignore[attr-defined]
    assert not hasattr(policy, "__dict__")
    assert WireProjectionPolicy.__slots__ == _FLAGS
    assert dataclasses.astuple(policy) == before


# ---------------------------------------------------------------- for_agent derivation


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("delegated", [False, True])
def test_for_agent_derives_the_legacy_inline_flags(agents, route, delegated):
    """The flags the passes used to re-read from the agent, now one fact."""
    agent = agents[route]
    if delegated:
        with delegated_child_context("child"):
            policy = WireProjectionPolicy.for_agent(agent)
    else:
        policy = WireProjectionPolicy.for_agent(agent)
    responses = agent.api_mode == "codex_responses"
    assert policy == WireProjectionPolicy(
        cross_protocol=not responses, as_written=replays_arguments_as_written(agent),
        mark_delegated_brief=responses and delegated,
    )


def test_project_rejects_a_non_policy(agents):
    with pytest.raises(TypeError, match="WireProjectionPolicy"):
        _project(agents["chat"], [{"role": "user", "content": "hi"}], policy={"cross_protocol": True})


# ---------------------------------------------------------------- projection properties


@_PROJECT_SETTINGS
@given(route=st.sampled_from(sorted(_ROUTES)), history=histories(), policy=valid_policies(), prefills=_PREFILLS)
def test_projection_is_deterministic_and_never_mutates_its_inputs(agents, route, history, policy, prefills):
    agent = agents[route]
    agent.prefill_messages = prefills
    history_before, prefills_before = copy.deepcopy(history), copy.deepcopy(prefills)
    try:
        first = _project(agent, history, policy)
        second = _project(agent, history, policy)
    finally:
        agent.prefill_messages = []
    assert first == second
    assert history == history_before
    assert prefills == prefills_before
    rows = first[0]
    if policy.strip_whitespace:
        assert all(r["content"] == r["content"].strip() for r in rows if isinstance(r.get("content"), str))


@_PROJECT_SETTINGS
@given(route=st.sampled_from(sorted(_ROUTES)), history=histories(), prefills=_PREFILLS, delegated=st.booleans())
def test_default_projection_is_the_for_agent_projection(agents, route, history, prefills, delegated):
    agent = agents[route]
    agent.prefill_messages = prefills
    try:
        if delegated:
            with delegated_child_context("child"):
                explicit = _project(agent, copy.deepcopy(history), WireProjectionPolicy.for_agent(agent))
                default = _project(agent, copy.deepcopy(history))
        else:
            explicit = _project(agent, copy.deepcopy(history), WireProjectionPolicy.for_agent(agent))
            default = _project(agent, copy.deepcopy(history))
    finally:
        agent.prefill_messages = []
    assert default == explicit
    assert json.dumps(default, sort_keys=False) == json.dumps(explicit, sort_keys=False)
