"""Only official Codex OAuth attempts native compaction independent of model name.

Both the destination capability (``resolve_native_compaction_capabilities``) and the
per-request gate (``native_compaction_context_management``) must agree, and the request
gate must exclude relays even when a trusted proxy advertises native compaction.
"""

from types import SimpleNamespace

import pytest

from agent.compaction.modes.native import (
    native_compaction_context_management,
    resolve_native_compaction_capabilities,
)

_CODEX = "https://chatgpt.com/backend-api/codex"


@pytest.mark.parametrize("model,provider,base_url,eligible", [
    ("future-model", "openai-codex", _CODEX, True),
    ("future-model", "openai", _CODEX, False),
    ("future-model", "openai-codex", "https://relay.example/v1", False),
    ("future-model", "openai-api", "https://api.openai.com/v1", False),
    ("gpt-5.2", "openai-codex", _CODEX, True),
    ("gpt-5.2", "openai-api", "https://api.openai.com/v1", False),
    ("gpt-6.1-sol", "openai-codex", _CODEX, True),
    ("gpt-6-luna", "openai-codex", _CODEX, True),
    (None, "openai-codex", _CODEX, False),
    ("  ", "openai-codex", _CODEX, False),
    ("gpt-6-astra", "openai-codex", _CODEX, True),
    ("gpt-6.2-astra", "openai-codex", _CODEX, True),
    ("gpt-6.2-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.2-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.2-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6.2-sol", "openai-codex", _CODEX, True),
    ("gpt-6.2-sol", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.2-sol", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.2-sol-900k", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.3-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.3-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra-900k", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.3-astra-900k", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.3-astra-900k", "openai", _CODEX, False),
    ("openai/gpt-6.3-astra", "openai-codex", _CODEX, True),
    ("GPT-6-ASTRA", "openai-codex", "https://chatgpt.com:443/backend-api/codex/", True),
    ("gpt-6-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6-astra-900k", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6-astra-900k", "openai", "https://api.openai.com/v1", False),
    ("gpt-6-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6-astra", "openai", _CODEX, False),
    ("gpt-6-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6-astra", "openai-codex", "https://chatgpt.com.example/backend-api/codex", False),
    ("gpt-6-astra", "openai-codex", "http://chatgpt.com/backend-api/codex", False),
    ("gpt-6-astra", "openai-codex", None, False),
    ("gpt-5.6", "openai", "https://api.openai.com/v1", True),
    ("gpt-5.6", "openai-codex", _CODEX, True),
    ("gpt-5.6", "openai-codex", "https://relay.example/v1", False),
])
def test_codex_capability_and_request_gate_agree(model, provider, base_url, eligible):
    is_codex = provider == "openai-codex"
    resolved = resolve_native_compaction_capabilities(
        model=model, provider=provider, base_url=base_url, is_codex_backend=is_codex,
    )
    assert resolved["native_compaction"] is eligible
    agent = SimpleNamespace(
        model=model, provider=provider, base_url=base_url,
        codex_responses_native_compaction=True, compression_enabled=True,
        capabilities={"openai_native_compaction": True},
    )
    # A stale positive capability after a route switch must not override the current URL.
    for runtime in (None, resolved, {"native_compaction": True}):
        agent.runtime_capabilities = runtime
        payload = native_compaction_context_management(agent, is_codex_backend=is_codex)
        assert (payload is not None) is eligible


def _native_codex_agent(model, tmp_path, monkeypatch, *, mode=None):
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    setting = "" if mode is None else f"  codex_responses_native: {mode}\n"
    (tmp_path / "config.yaml").write_text(
        f"compression:\n{setting}  codex_responses_compact_threshold: 2048\n", encoding="utf-8",
    )
    return AIAgent(
        model=model, provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=[],
    )


def _checkpoint_history(model):
    return [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "OK", "codex_reasoning_items": [{
            "type": "compaction", "encrypted_content": "sealed",
            "_issuer_kind": "codex_backend", "_issuer_model": model,
        }]},
    ]


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"])
def test_large_context_picker_replays_checkpoint_only_with_native_compaction(model, tmp_path, monkeypatch):
    agent = _native_codex_agent(f"{model}-900k", tmp_path, monkeypatch)
    history = [*_checkpoint_history(model), {"role": "user", "content": "next"}]

    def request():
        kwargs = agent._build_api_kwargs(history, tools_for_api=[])
        return agent._get_transport().preflight_kwargs(kwargs, sanitize_harmony_tokens=True)

    wire = request()
    assert wire["model"] == model
    assert wire["context_management"] == [{"type": "compaction", "compact_threshold": 2048}]
    assert wire["input"][0] == {"type": "compaction", "encrypted_content": "sealed"}
    old_reply = [{"type": "output_text", "text": "old reply"}]
    assert not any(item.get("content") == old_reply for item in wire["input"])

    monkeypatch.setattr(agent, "codex_responses_native_compaction", False)
    local = request()
    assert "context_management" not in local
    assert not any(item.get("type") == "compaction" for item in local["input"])
    assert any(item.get("content") == old_reply for item in local["input"])


@pytest.mark.parametrize("reject_parameter", [False, True])
@pytest.mark.parametrize("repeats,reserve", [(100_000, 0), (85_000, 32_000)])
def test_checkpoint_rejection_does_not_send_oversized_plaintext(
    tmp_path, monkeypatch, reject_parameter, repeats, reserve,
):
    import json

    import httpx

    from agent.chat_completion_helpers import estimate_request_context_tokens

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, mode="true")
    agent.max_tokens = reserve or None
    history = _checkpoint_history(agent.model)
    history[1]["content"] = "discardable " * repeats
    requests = []

    def send(client, request, **kwargs):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            error = {"code": "invalid_encrypted_content", "message": "The encrypted content could not be verified."}
            if reject_parameter:
                error = {"code": "invalid_request_error", "message": "Unknown parameter: 'context_management'"}
            return httpx.Response(400, request=request, json={"error": error})
        return httpx.Response(400, request=request, json={"error": {"message": "bad format"}})

    monkeypatch.setattr(httpx.Client, "send", send)
    result = agent.run_conversation("NEW_TASK", conversation_history=history)
    assert requests[0]["input"][0]["type"] == "compaction"
    assert "context_management" in requests[0]
    sizes = [estimate_request_context_tokens(body) for body in requests]
    assert max(sizes) + reserve <= agent.context_compressor.context_length, sizes
    assert len(requests) == 1
    assert result["failure_reason"] == "context_overflow"
    assert not result.get("compression_exhausted")
    assert sum(row.get("content") == "NEW_TASK" for row in result["messages"]) == 1


def test_checkpoint_retry_compacts_without_repeating_tool(tmp_path, monkeypatch):
    from tests.agent.test_run_agent_codex_responses import (
        _codex_message_response, _codex_tool_call_response, _patch_agent_bootstrap,
    )

    _patch_agent_bootstrap(monkeypatch)
    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, mode="true")
    history = _checkpoint_history(agent.model)
    history[2:2] = [row for i in range(30) for row in (
        {"role": "user", "content": f"question {i}"},
        {"role": "assistant", "content": "discardable " * 3500},
    )]
    requests, calls = [], []

    class RejectedCheckpoint(Exception):
        status_code = 400

    def respond(kwargs):
        requests.append(kwargs["input"])
        if len(requests) == 1:
            return _codex_tool_call_response()
        if len(requests) == 2:
            raise RejectedCheckpoint("invalid_encrypted_content: The encrypted content could not be verified.")
        return _codex_message_response("done")

    def execute(assistant, messages, task_id, *args):
        for call in assistant.tool_calls:
            calls.append(call.id)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": "TOOL_RESULT"})

    monkeypatch.setattr(agent, "_interruptible_api_call", respond)
    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    monkeypatch.setattr(agent.context_compressor, "_generate_summary", lambda *a, **kw: "LOCAL_SUMMARY")
    result = agent.run_conversation("NEW_TASK", conversation_history=history)
    assert result["final_response"] == "done"
    first, rejected, retry = requests
    assert first[0]["type"] == rejected[0]["type"] == "compaction"
    assert "LOCAL_SUMMARY" in str(retry)
    assert str(retry).count("NEW_TASK") == str(retry).count("TOOL_RESULT") == 1
    followup = agent.run_conversation("NEXT_TASK", conversation_history=result["messages"])
    assert followup["final_response"] == "done"
    assert len(requests) == 4 and str(requests[-1]).count("NEXT_TASK") == 1
    assert calls == ["call_1"]


@pytest.mark.parametrize("mode", [None, "true"])
def test_new_codex_model_retries_without_native_compaction_on_rejection(tmp_path, monkeypatch, mode):
    agent = _native_codex_agent("future-model", tmp_path, monkeypatch, mode=mode)
    requests = []

    class UnsupportedParameter(Exception):
        status_code = 400

    def respond(kwargs):
        requests.append(kwargs)
        if "context_management" in kwargs:
            raise UnsupportedParameter("Unknown parameter: 'context_management'")
        return SimpleNamespace(
            output=[], output_text="OK", status="completed", model=agent.model,
            usage=SimpleNamespace(input_tokens=5, output_tokens=1, total_tokens=6),
        )

    monkeypatch.setattr(agent, "_interruptible_api_call", respond)
    result = agent.run_conversation("Say OK", conversation_history=_checkpoint_history(agent.model))

    assert result["final_response"] == "OK"
    first, retry = requests
    assert first["context_management"] == [{"type": "compaction", "compact_threshold": 2048}]
    assert first["input"][0]["type"] == "compaction"
    assert "context_management" not in retry
    assert not any(item.get("type") == "compaction" for item in retry["input"])
    assert any(item.get("content") == [{"type": "output_text", "text": "old reply"}] for item in retry["input"])
    assert agent.compression_enabled
    assert native_compaction_context_management(agent, is_codex_backend=True) is None
    # A provider's rejection is not a profile opt-out and must not follow a model switch.
    agent.switch_model("gpt-6.3-astra-900k", "openai-codex", api_key="test-key", base_url=_CODEX,
                       api_mode="codex_responses")
    assert native_compaction_context_management(agent, is_codex_backend=True)


@pytest.mark.parametrize("mode", ["auto", "false", '"off"', '"false"', "true", "unknown"])
def test_policy_tracks_the_current_destination_not_the_starting_provider(tmp_path, monkeypatch, mode):
    agent = _native_codex_agent("gpt-5.6", tmp_path, monkeypatch, mode=mode)
    agent.capabilities = {"openai_native_compaction": True}
    for provider, url, expected in [
        ("openai-codex", _CODEX, mode in {"auto", "true"}),
        ("openai", "https://api.openai.com/v1", mode == "true"),
        ("openai-codex", "https://relay.example/v1", False),
        ("openai-codex", _CODEX, mode in {"auto", "true"}),
    ]:
        agent.provider, agent.base_url = provider, url
        native = native_compaction_context_management(agent, is_codex_backend=provider == "openai-codex")
        assert (native is not None) is expected


@pytest.mark.parametrize("platform", ["cli", "desktop", "tui"])
def test_old_false_is_preserved_and_offered_auto_once_per_profile(tmp_path, monkeypatch, platform):
    from agent.status_output import deliver_kept_startup_notices
    from hermes_cli import config

    agent = _native_codex_agent("gpt-6.3-astra-900k", tmp_path, monkeypatch, mode="false")
    messages = []
    agent.notice_callback = lambda notice: messages.append(notice.text)
    agent.status_callback = lambda kind, text: messages.append(text)
    agent.platform = "cron"
    deliver_kept_startup_notices(agent)
    agent.platform = "cli"
    agent._oneshot_session = True
    deliver_kept_startup_notices(agent)
    assert not messages
    agent._oneshot_session = False
    agent.platform = platform
    deliver_kept_startup_notices(agent)
    deliver_kept_startup_notices(agent)
    offers = [text for text in messages if "hermes config set compression.codex_responses_native auto" in text]
    assert len(offers) == 1
    assert ("gateway host" in offers[0]) is (platform != "cli")
    assert config.read_user_config_raw()["compression"]["codex_responses_native"] is False
    assert native_compaction_context_management(agent, is_codex_backend=True) is None


def test_installer_and_cli_preserve_the_three_native_modes(tmp_path, monkeypatch):
    from hermes_cli import config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert config.seed_config_file(config.get_config_path())
    key = "codex_responses_native"
    assert config.load_config()["compression"][key] == "auto"
    for value, expected in [("false", False), ("true", True), ("auto", "auto")]:
        config.set_config_value(f"compression.{key}", value)
        assert config.load_config()["compression"][key] == expected
