"""Route-bound system-prompt identity ownership in ``prepare_iteration``.

Contract (AGT-03 / #169992): ``prepare_iteration`` is the single owner that
rebinds ``active_system_prompt`` to ``agent._cached_system_prompt`` whenever
the active route changes mid-turn. Individual fallback producers no longer
re-sync the loop's prompt copy by hand, while same-route local prompt overrides
(ASCII sanitization, compaction), mid-turn ``None`` cached prompts (wire
switch), and cross-turn reuse on a cached agent stay isolated.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import agent.chat_completion_helpers as cch
from agent.chat_completion_helpers import (
    FINISH_REASON_LENGTH,
    PARTIAL_STREAM_STUB_ID,
    rewrite_prompt_model_identity,
)
from agent.route_verdicts import reset_route_verdicts, route_visit
from agent.turn_iteration_prep import prepare_iteration


_PRIMARY_PROMPT = (
    "You are a helpful assistant.\n\n"
    "Conversation started: Wednesday, December 23, 2026\n"
    "Model: primary/model\n"
    "Provider: primary-provider"
)


def _make_loop_agent():
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            model="primary/model",
            provider="primary-provider",
            api_key="test-key-1234567890",
            base_url="https://primary.example/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = _PRIMARY_PROMPT
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False
        agent._fallback_chain = [
            {"provider": "fallback-provider", "model": "fallback/model"},
        ]
        agent._fallback_index = 0
        return agent


def _activate_fallback(agent, *, model="fallback/model", provider="fallback-provider", base_url="https://fallback.example/v1"):
    """Simulate a real fallback route bind + prompt identity rewrite without network I/O."""
    agent.model = model
    agent.provider = provider
    agent.base_url = base_url
    agent.api_mode = "chat_completions"
    agent._fallback_index = len(agent._fallback_chain)
    agent._fallback_activated = True
    reset_route_verdicts(agent)
    rewrite_prompt_model_identity(agent, model, provider)
    return True


def _sent_system_text(call_kwargs: dict) -> str:
    msgs = call_kwargs.get("messages") or []
    assert msgs and msgs[0]["role"] == "system"
    content = msgs[0]["content"]
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def test_content_filter_fallback_syncs_system_prompt_identity():
    """Real run_conversation: content-filter stream stall fallback (turn_truncation.py)
    must deliver the fallback route's Model:/Provider: identity on the next request."""
    from tests.agent.test_run_agent import _mock_assistant_msg, _mock_response

    agent = _make_loop_agent()
    captured_system_prompts: list[str] = []

    filter_stub = SimpleNamespace(
        id=PARTIAL_STREAM_STUB_ID,
        model="primary/model",
        choices=[
            SimpleNamespace(
                index=0,
                message=_mock_assistant_msg(content="Writing..."),
                finish_reason=FINISH_REASON_LENGTH,
            )
        ],
        usage=None,
        _dropped_tool_names=["write_file"],
        _content_filter_terminated=True,
    )
    recovery = _mock_response(content="Answered on fallback.", finish_reason="stop")
    responses = iter([filter_stub, recovery])

    def _create(**kwargs):
        captured_system_prompts.append(_sent_system_text(kwargs))
        return next(responses)

    agent.client.chat.completions.create.side_effect = _create

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch.object(agent, "_try_activate_fallback", side_effect=lambda reason=None: _activate_fallback(agent)),
    ):
        result = agent.run_conversation("write me a long file")

    assert result["completed"] is True
    assert result["final_response"] == "Answered on fallback."
    assert len(captured_system_prompts) == 2
    assert "Model: primary/model" in captured_system_prompts[0]
    assert "Provider: primary-provider" in captured_system_prompts[0]
    assert "Model: fallback/model" in captured_system_prompts[1]
    assert "Provider: fallback-provider" in captured_system_prompts[1]
    assert "Model: primary/model" not in captured_system_prompts[1]


def test_empty_response_fallback_syncs_system_prompt_identity():
    """Real run_conversation: empty-response fallback delivers the fallback identity
    through prepare_iteration without an inline sync in turn_empty_response.py."""
    from tests.agent.test_run_agent import _mock_response

    agent = _make_loop_agent()
    agent._empty_content_retries = 0
    captured_system_prompts: list[str] = []

    empty_resp = _mock_response(content="", finish_reason="stop")
    recovery = _mock_response(content="Recovered after empty.", finish_reason="stop")
    responses = iter([empty_resp, recovery])

    def _create(**kwargs):
        captured_system_prompts.append(_sent_system_text(kwargs))
        return next(responses)

    agent.client.chat.completions.create.side_effect = _create

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.turn_empty_response._retry_empty", return_value=(None, None, False)),
        patch.object(agent, "_try_activate_fallback", side_effect=lambda reason=None: _activate_fallback(agent)),
    ):
        result = agent.run_conversation("hello")

    assert result["completed"] is True
    assert result["final_response"] == "Recovered after empty."
    assert len(captured_system_prompts) == 2
    assert "Model: fallback/model" in captured_system_prompts[1]
    assert "Provider: fallback-provider" in captured_system_prompts[1]
    assert "Model: primary/model" not in captured_system_prompts[1]


def test_same_route_local_prompt_override_survives_prepare_iteration():
    """Negative control: a local ASCII-sanitized or compacted active_system_prompt
    on the SAME route must not be overwritten by agent._cached_system_prompt."""
    agent = _make_loop_agent()
    messages = [{"role": "user", "content": "hi"}]

    prep0 = prepare_iteration(
        agent,
        messages=messages,
        api_call_count=0,
        active_system_prompt=_PRIMARY_PROMPT,
        turn_id="turn-1",
    )
    assert prep0.active_system_prompt == _PRIMARY_PROMPT

    ascii_override = "You are a helpful assistant (ASCII sanitized)."
    prep1 = prepare_iteration(
        agent,
        messages=messages,
        api_call_count=1,
        active_system_prompt=ascii_override,
        turn_id="turn-1",
    )
    assert prep1.active_system_prompt == ascii_override


def test_midturn_route_change_with_null_cached_prompt_never_clobbers_active():
    """Negative control: a mid-turn wire/model switch that sets _cached_system_prompt=None
    must preserve active_system_prompt and advance the bound route key."""
    agent = _make_loop_agent()
    messages = [{"role": "user", "content": "hi"}]

    prep0 = prepare_iteration(
        agent,
        messages=messages,
        api_call_count=0,
        active_system_prompt=_PRIMARY_PROMPT,
        turn_id="turn-wire",
    )
    assert prep0.active_system_prompt == _PRIMARY_PROMPT

    # Simulate nous_wire / switch_model changing route and nulling cached prompt.
    agent.model = "wire/model"
    agent.provider = "nous"
    reset_route_verdicts(agent)
    agent._cached_system_prompt = None

    prep1 = prepare_iteration(
        agent,
        messages=messages,
        api_call_count=1,
        active_system_prompt=_PRIMARY_PROMPT,
        turn_id="turn-wire",
    )
    assert prep1.active_system_prompt == _PRIMARY_PROMPT


def test_cross_turn_isolation_preserves_new_turn_initial_prompt():
    """Negative control: on a cached gateway agent reused across turns, a new turn_id
    binds its initial route key without overwriting its initial active_system_prompt."""
    agent = _make_loop_agent()
    messages = [{"role": "user", "content": "turn 1"}]

    # Turn 1 starts on primary, then falls back.
    prepare_iteration(
        agent,
        messages=messages,
        api_call_count=0,
        active_system_prompt=_PRIMARY_PROMPT,
        turn_id="turn-1",
    )
    _activate_fallback(agent)
    prep_fb = prepare_iteration(
        agent,
        messages=messages,
        api_call_count=0,
        active_system_prompt=_PRIMARY_PROMPT,
        turn_id="turn-1",
    )
    assert "Model: fallback/model" in prep_fb.active_system_prompt

    # Turn 2 starts on restored primary with a distinct turn-specific initial prompt.
    agent.model = "primary/model"
    agent.provider = "primary-provider"
    agent.base_url = "https://primary.example/v1"
    reset_route_verdicts(agent)
    agent._cached_system_prompt = _PRIMARY_PROMPT
    turn2_initial = "Turn 2 custom initial prompt"

    prep_t2 = prepare_iteration(
        agent,
        messages=[{"role": "user", "content": "turn 2"}],
        api_call_count=0,
        active_system_prompt=turn2_initial,
        turn_id="turn-2",
    )
    assert prep_t2.active_system_prompt == turn2_initial


# --- One owner for every route move: loop replays through the real fallback binder ------------
#
# Property: every ``rewrite_prompt_model_identity`` call is preceded by a route move (the route
# visit advanced since the last request went out), and the very next request carries the rewritten
# ``Model:``/``Provider:`` identity. ``prepare_iteration`` is the only code that rebinds the loop's
# prompt copy; no fallback producer patches the in-flight request by hand. The no-move control
# shows the checker is not vacuous: an identity rewrite without a route move is never delivered.

_FALLBACK_BASE = "https://fallback.example/v1"


def _real_fallback_binder(agent, fallback_client):
    """Run the real ``try_activate_fallback`` -> ``bind_route_entry`` chain with a network-free
    client resolution, so the route move and the identity rewrite are production code."""
    from agent.route_binding import RouteEntryClient

    fallback_client.base_url = _FALLBACK_BASE
    fallback_client.api_key = "fallback-key-1234567890"

    def _resolve(entry, provider, model, **_kw):
        return RouteEntryClient(fallback_client, model, True, "chat_completions", None)

    return patch("agent.route_binding.resolve_route_entry_client", side_effect=_resolve)


def _no_move_activation(agent):
    """Single-fault mutant of a fallback producer: rewrites the identity, never moves the route."""
    def _activate(reason=None, reset_at=None):
        agent._fallback_index = len(agent._fallback_chain)
        cch.rewrite_prompt_model_identity(agent, "fallback/model", "fallback-provider")
        return True
    return _activate


def _empty_choices():
    return SimpleNamespace(id="x", model="primary/model", choices=[], usage=None, error=None)


def _filter_stub():
    from tests.agent.test_run_agent import _mock_assistant_msg

    return SimpleNamespace(
        id=PARTIAL_STREAM_STUB_ID, model="primary/model",
        choices=[SimpleNamespace(index=0, message=_mock_assistant_msg(content="Writing..."),
                                 finish_reason=FINISH_REASON_LENGTH)],
        usage=None, _dropped_tool_names=[], _content_filter_terminated=True,
    )


def _rate_limit_error():
    err = RuntimeError("Error code: 429 - rate limit exceeded, please retry later")
    err.status_code = 429
    return err


def _run_scenario(scenario: str, *, move: bool):
    """Replay one turn; returns (result, events). ``events`` interleaves the identity rewrites
    and the requests the client saw, each stamped with the route visit at that moment."""
    from tests.agent.test_run_agent import _mock_response

    agent = _make_loop_agent()
    events: list[tuple] = [("start", route_visit(agent))]
    real_rewrite = cch.rewrite_prompt_model_identity

    def _recording_rewrite(a, model, provider):
        events.append(("rewrite", model, provider, route_visit(a)))
        return real_rewrite(a, model, provider)

    first = {
        "content_filter": _filter_stub, "empty_choices": _empty_choices,
        "rate_limit": _rate_limit_error, "codex_app_server": None,
    }[scenario]
    replies = iter(([] if first is None else [first()])
                   + [_mock_response(content="Answered on fallback.", finish_reason="stop")])

    def _create(**kwargs):
        events.append(("request", _sent_system_text(kwargs), route_visit(agent)))
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    agent.client.chat.completions.create.side_effect = _create
    fallback_client = MagicMock()
    fallback_client.chat.completions.create.side_effect = _create

    patches = [
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.chat_completion_helpers.rewrite_prompt_model_identity", _recording_rewrite),
        patch("agent.retry_utils.jittered_backoff", return_value=0.0),
    ]
    if move:
        patches.append(_real_fallback_binder(agent, fallback_client))
    else:
        patches.append(patch.object(agent, "_try_activate_fallback", side_effect=_no_move_activation(agent)))
    if scenario == "codex_app_server":
        agent.api_mode = "codex_app_server"
        codex_failure = {"error": "429 Too Many Requests: rate limit exceeded", "api_calls": 1,
                         "messages": [], "completed": False, "failed": True}
        patches.append(patch.object(agent, "_run_codex_app_server_turn", return_value=codex_failure))

    from contextlib import ExitStack
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        result = agent.run_conversation("write me a long file")
    return result, events


def _identity_violations(events) -> list[str]:
    """Every rewrite must follow a route move and be carried by the next request."""
    violations = []
    last_visit = events[0][1]
    for i, ev in enumerate(events):
        if ev[0] == "request":
            last_visit = ev[2]
            continue
        if ev[0] != "rewrite":
            continue
        _, model, provider, visit = ev
        if visit <= last_visit:
            violations.append(f"rewrite to {model} without a route move")
        nxt = next((e for e in events[i + 1:] if e[0] == "request"), None)
        if nxt is None or f"Model: {model}" not in nxt[1] or f"Provider: {provider}" not in nxt[1]:
            violations.append(f"rewrite to {model} not carried by the next request")
    return violations


_SCENARIOS = ["content_filter", "empty_choices", "rate_limit", "codex_app_server"]


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_every_identity_rewrite_follows_a_route_move_and_reaches_the_next_request(scenario):
    result, events = _run_scenario(scenario, move=True)

    assert result["final_response"] == "Answered on fallback.", result
    rewrites = [e for e in events if e[0] == "rewrite"]
    requests = [e for e in events if e[0] == "request"]
    assert rewrites, "the fallback must rewrite the prompt identity"
    assert _identity_violations(events) == []
    final_system = requests[-1][1]
    assert "Model: fallback/model" in final_system
    assert "Provider: fallback-provider" in final_system
    assert "Model: primary/model" not in final_system


@pytest.mark.parametrize("scenario", [s for s in _SCENARIOS if s != "codex_app_server"])
def test_identity_rewrite_without_route_move_is_flagged(scenario):
    """Negative control: the same turn with a producer that rewrites the identity but never moves
    the route. The rewrite is not delivered, and the property checker reports it. (The codex
    app-server has no no-move variant: leaving ``codex_app_server`` for the generic loop always
    changes ``api_mode``, part of the route key.)"""
    _result, events = _run_scenario(scenario, move=False)

    assert [e for e in events if e[0] == "rewrite"], "the mutant producer still rewrites"
    violations = _identity_violations(events)
    assert any("without a route move" in v for v in violations)
    assert any("not carried by the next request" in v for v in violations)


def test_codex_app_server_fallback_delivers_fallback_identity_on_first_generic_request():
    """The codex app-server falls back BEFORE the turn's first ``prepare_iteration``: the loop-entry
    seed binds the starting route, so the first generic request adopts the fallback prompt."""
    _result, events = _run_scenario("codex_app_server", move=True)

    requests = [e for e in events if e[0] == "request"]
    assert len(requests) == 1
    assert "Model: fallback/model" in requests[0][1]
    assert "Provider: fallback-provider" in requests[0][1]
    assert "Model: primary/model" not in requests[0][1]


def test_cache_decorated_system_prompt_keeps_breakpoints_after_fallback():
    """Replaces the per-site in-place patch tests: the rebuilt fallback request is re-decorated
    from the adopted prompt, so its system message keeps its cache breakpoints and the identity."""
    from tests.agent.test_run_agent import _mock_response

    agent = _make_loop_agent()
    systems: list = []
    replies = iter([_empty_choices(), _mock_response(content="ok", finish_reason="stop")])

    def _create(**kwargs):
        systems.append(kwargs["messages"][0]["content"])
        return next(replies)

    agent.client.chat.completions.create.side_effect = _create
    fallback_client = MagicMock()
    fallback_client.chat.completions.create.side_effect = _create

    def _cache_on(**_kw):
        return True, True

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch.object(agent, "_anthropic_prompt_cache_policy", side_effect=_cache_on),
        _real_fallback_binder(agent, fallback_client),
    ):
        agent._use_prompt_caching, agent._use_native_cache_layout = True, True
        agent.ephemeral_system_prompt = "Ephemeral tail."
        result = agent.run_conversation("hello")

    assert result["final_response"] == "ok"
    assert len(systems) == 2
    for content in systems:
        assert isinstance(content, list) and content
        assert any(part.get("cache_control") for part in content)
    text = "".join(part.get("text", "") for part in systems[1])
    assert "Model: fallback/model" in text and "Provider: fallback-provider" in text
    assert "Model: primary/model" not in text
    assert text.rstrip().endswith("Ephemeral tail.")
