"""Regression for #84207: a queued user steer must not acquire a stop bubble.

The carrier's general interrupted-turn visibility floor is for system stops, not
the intentional handoff to a newer user message. Exercise the gateway's actual
queued-followup delivery boundary, preserving system-stop visibility.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner


async def _true_coro():
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_reason", "system_stop"),
    [
        ("interrupted_by_user", False),
        ("interrupted_during_api_call", False),
        ("interrupted_by_system(session_turn_lease_lost)", True),
        ("interrupted_during_api_call(session_turn_lease_lost)", True),
    ],
)
async def test_queued_followup_emits_only_system_stop_notice(
    monkeypatch, exit_reason, system_stop,
):
    runner = object.__new__(GatewayRunner)
    notices = []
    followups = []
    cleaned_up = []

    async def deliver(_ctx, _adapter, shaped_response, _result, _stream_task):
        notices.append(
            shaped_response.get("final_response")
            if isinstance(shaped_response, dict) else shaped_response
        )

    async def refresh(_key, _sid):
        return None

    async def run_followup(**kwargs):
        followups.append(kwargs["message"])
        return {"final_response": "answer to new message", "messages": []}

    event = SimpleNamespace(source=None, internal=True, message_id=None, channel_prompt=None,
                            message_type=None, reply_expected=None)

    monkeypatch.setattr(runner, "_run_agent_deliver_first_response", deliver)
    monkeypatch.setattr(
        "gateway.run_turn.register_bubble_cleanup",
        lambda response, ctx: cleaned_up.append(response),
    )
    monkeypatch.setattr(runner, "_refresh_agent_cache_message_count", refresh)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: None)
    monkeypatch.setattr(runner, "_run_agent", run_followup)
    monkeypatch.setattr(runner, "_followup_superseded", lambda *_a, **_k: False)
    monkeypatch.setattr(runner, "_rotate_durable_active_turn", lambda *_a, **_k: _true_coro())
    monkeypatch.setattr(runner, "_reply_is_private", lambda *_a, **_k: False)
    monkeypatch.setattr(runner, "_follow_up_turn_event", lambda *_a, **_k: nullcontext((None, event)))
    monkeypatch.setattr(runner, "_follow_up_turn_scope", lambda *_a, **_k: nullcontext())
    import gateway.run_turn_followup_ack as _ack
    monkeypatch.setattr(_ack, "_run_followup_processing_hook", lambda *_a, **_k: _true_coro())

    ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="chat"),
        session_id="s", session_key="key", run_generation=1,
        _interrupt_depth=0, history=[], _status_thread_metadata=None,
        channel_prompt=None, context_prompt="", result_holder=[None],
    )
    notice = "Operation interrupted: " + (
        "system stop (session turn lease lost)."
        if system_stop else "stopped for a new user message."
    )
    sentinel = "Operation interrupted: waiting for model response (1.2s elapsed)."
    result = {
        "interrupted": True, "turn_exit_reason": exit_reason,
        # Raw result keeps the legacy sentinel; the shaped response carries the normalized notice.
        "final_response": sentinel if system_stop else notice,
    }
    response = {
        "interrupted": True, "turn_exit_reason": exit_reason,
        "final_response": notice if system_stop else "",
    }

    out = await runner._run_agent_queued_followup(
        ctx, None, "new message", None, response, result, None,
    )

    assert notices == ([notice] if system_stop else [])
    assert followups == ["new message"]
    assert cleaned_up == ([response] if system_stop else [])
    assert out["final_response"] == "answer to new message"
