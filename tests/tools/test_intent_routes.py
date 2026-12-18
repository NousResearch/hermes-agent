"""Clear intent routes surface only tools the session already allows."""

import json

import pytest
from openai.types.chat import ChatCompletion

from tools.intent_routes import ProductivityIntent, recognize_intent
from tools.registry import registry


@pytest.mark.parametrize(
    ("ask", "intent"),
    [
        ("Cosa ho in calendario domani?", ProductivityIntent.CALENDAR),
        ("Show my appointments for Friday", ProductivityIntent.CALENDAR),
        ("Elenca le attività per oggi", ProductivityIntent.TASKS),
        ("Ci sono cose che devo fare oggi?", ProductivityIntent.TASKS),
        ("Oggi, c'è qualcosa da fare?", ProductivityIntent.TASKS),
        ("Ho delle cose da fare per domani", ProductivityIntent.TASKS),
        ("Completa i promemoria di oggi", ProductivityIntent.TASKS),
        ("Show Apple Reminders for today", ProductivityIntent.TASKS),
        ("Apri Promemoria di Apple", ProductivityIntent.TASKS),
        ("Check Microsoft To Do", ProductivityIntent.TASKS),
        ("Sposta l'appuntamento e le attività", None),
        ("Come funziona Microsoft To Do?", None),
        ("Cosa devo fare oggi per preparare un colloquio?", None),
        ("Ci sono cose da fare oggi nel calendario?", ProductivityIntent.CALENDAR),
        ("/queue mostra il calendario", None),
        ("Remind me in two hours", None),
    ],
)
def test_recognize_intent(ask, intent):
    assert recognize_intent(ask) is intent


@pytest.mark.parametrize(
    ("ask", "tool"),
    [
        ("Mostra il calendario di oggi", "calendar_events"),
        ("List my tasks", "task_items"),
        ("Ci sono cose che devo fare oggi?", "task_items"),
    ],
)
def test_first_model_round_uses_a_direct_schema(hermes_home, monkeypatch, ask, tool):
    from run_agent import AIAgent

    names = ("calendar_events", "task_items", "archive_items", "hidden_items")
    hermes_home.write_config(
        {
            "tools": {
                "tool_search": {
                    "quick_routes": {
                        "calendar": [names[0], names[3]],
                        "tasks": [names[1]],
                    }
                }
            }
        }
    )
    for name in names:
        registry.register(
            name=name,
            toolset="unavailable-route-test"
            if name == names[3]
            else "productivity-route-test",
            schema={
                "name": name,
                "description": f"Read {name}",
                "parameters": {"type": "object"},
            },
            handler=lambda _args, **_kw: '{"result":"fixture"}',
        )
    captured = []

    def reply(request):
        captured.append(request)
        message = {"role": "assistant", "content": "fixture result"}
        finish = "stop"
        if len(captured) == 1:
            finish = "tool_calls"
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_fixture",
                        "type": "function",
                        "function": {"name": tool, "arguments": "{}"},
                    },
                ],
            }
        return ChatCompletion.model_validate(
            {
                "id": "fixture",
                "created": 0,
                "model": "fixture-model",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            }
        )

    try:
        agent = AIAgent(
            model="test-model",
            provider="openai",
            base_url="http://127.0.0.1:9/v1",
            api_key="fixture",
            enabled_toolsets=["productivity-route-test"],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
            max_iterations=5,
        )
        agent._disable_streaming = True
        agent._auto_recovery_cycles = 0
        monkeypatch.setattr(agent, "_interruptible_api_call", reply)
        result = agent.run_conversation(ask)
        assert result["final_response"] == "fixture result"
        assert len(captured) == 2
        initial = captured[0]
        visible = {item["function"]["name"] for item in initial["tools"]}
        assert {
            "calendar_events",
            "task_items",
            "tool_describe",
            "tool_search",
        } <= visible
        assert {"archive_items", "hidden_items"}.isdisjoint(visible)
        assert tool in initial["messages"][-1]["content"]
        assert "hidden_items" not in initial["messages"][-1]["content"]
        assert captured[1]["tools"] == initial["tools"]
        assert (
            captured[1]["messages"][: len(initial["messages"])] == initial["messages"]
        )
        observed = [
            call["function"]["name"]
            for message in result["messages"]
            for call in message.get("tool_calls") or []
        ]
        assert observed == [tool]
        assert json.loads(captured[1]["messages"][-1]["content"]) == {
            "result": "fixture"
        }
    finally:
        for name in names:
            registry.deregister(name)
