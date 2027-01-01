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

from agent.chat_completion_helpers import (
    FINISH_REASON_LENGTH,
    PARTIAL_STREAM_STUB_ID,
    rewrite_prompt_model_identity,
)
from agent.route_verdicts import reset_route_verdicts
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
