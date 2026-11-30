"""Same-home Codex rotation preserves the request prefix during an active turn."""

import base64
import copy
import json
import time
from types import SimpleNamespace

import pytest

from agent.credential_pool import load_pool
from hermes_cli import auth
from run_agent import AIAgent

BASE = "https://chatgpt.com/backend-api/codex"


def token(label, *, subject="person", account="workspace", exp=None):
    claims = {
        "sub": subject,
        "https://api.openai.com/auth": {"chatgpt_account_id": account},
        "exp": exp if exp is not None else time.time() + 3600,
        "jti": label,
    }
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{payload}.signature"


def store(home, key, refresh="refresh"):
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "openai-codex": {
                        "tokens": {"access_token": key, "refresh_token": refresh},
                        "last_refresh": "2026-11-10T00:00:00Z",
                    }
                },
            }
        )
    )


@pytest.mark.parametrize(
    ("replacement_account", "use_pool"),
    [("workspace", True), ("other-workspace", True), ("workspace", False)],
    ids=["same-account", "different-account", "explicit-key"],
)
def test_active_turn_adopts_same_account_codex_rotation(
    tmp_path, monkeypatch, replacement_account, use_pool
):
    root = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    old, fresh = token("old"), token("fresh", account=replacement_account)
    store(root, old)
    pool = load_pool("openai-codex") if use_pool else None
    tool = {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "test",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    monkeypatch.setattr("model_tools.get_tool_definitions", lambda **kw: [tool])
    monkeypatch.setattr("model_tools.check_toolset_requirements", dict)
    agent = AIAgent(
        model="gpt-5-codex",
        provider="openai-codex",
        api_mode="codex_responses",
        base_url=BASE,
        api_key=old,
        quiet_mode=True,
        max_iterations=4,
        skip_context_files=True,
        skip_memory=True,
        credential_pool=pool,
    )
    agent._cleanup_task_resources = lambda *a: None
    agent._persist_session = lambda *a, **kw: None
    agent._save_trajectory = lambda *a, **kw: None
    history = [
        {"role": "user", "content": "Remember quiz score 7"},
        {"role": "assistant", "content": "Remembered"},
    ]
    saved_history = copy.deepcopy(history)
    requests, keys, effects = [], [], []

    def response(items):
        return SimpleNamespace(
            output=items,
            usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
            status="completed",
            model="gpt-5-codex",
        )

    replies = [
        response(
            [
                SimpleNamespace(
                    type="function_call",
                    id="fc_1",
                    call_id="call_1",
                    name="terminal",
                    arguments="{}",
                )
            ]
        ),
        response(
            [
                SimpleNamespace(
                    type="message",
                    status="completed",
                    content=[SimpleNamespace(type="output_text", text="done")],
                )
            ]
        ),
    ]

    def api_call(kwargs):
        requests.append(copy.deepcopy(kwargs))
        keys.append(agent.api_key)
        assert agent.client.api_key == agent._client_kwargs["api_key"] == agent.api_key
        return replies.pop(0)

    def execute(assistant_message, messages, task_id, *args):
        effects.append("once")
        store(root, fresh, "peer-rotated")
        for call in assistant_message.tool_calls:
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": '{"ok":true}'}
            )

    monkeypatch.setattr(agent, "_interruptible_api_call", api_call)
    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    monkeypatch.setattr(
        auth, "refresh_codex_oauth_pure", lambda *a, **kw: pytest.fail("extra POST")
    )
    result = agent.run_conversation("continue quiz", conversation_history=history)
    assert result["completed"] and result["final_response"] == "done"
    expected = fresh if replacement_account == "workspace" and use_pool else old
    assert keys == [old, expected] and effects == ["once"]
    assert history == saved_history
    assert requests[0]["instructions"] == requests[1]["instructions"]
    assert requests[0]["tools"] == requests[1]["tools"]
    assert requests[0]["model"] == requests[1]["model"] == "gpt-5-codex"
    assert requests[1]["input"][: len(requests[0]["input"])] == requests[0]["input"]
    agent.client.close()
