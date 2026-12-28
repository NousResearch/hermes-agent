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


def _native_codex_agent(model, tmp_path, monkeypatch, *, mode=None, **options):
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    setting = "" if mode is None else f"  codex_responses_native: {mode}\n"
    (tmp_path / "config.yaml").write_text(
        f"compression:\n{setting}  codex_responses_compact_threshold: 2048\n", encoding="utf-8",
    )
    return AIAgent(
        model=model, provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=[], **options,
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


def _offline_responses(monkeypatch, *, reject=False, on_request=None):
    import httpx
    import json

    requests = []

    def send(client, request, **kwargs):
        assert request.url.path.endswith("/responses")
        body = json.loads(request.content)
        requests.append(body)
        outcome = on_request(body) if on_request else None
        if isinstance(outcome, httpx.Response):
            outcome.request = request
            return outcome
        if reject == "encrypted" and len(requests) == 1:
            return httpx.Response(400, request=request, json={"error": {
                "type": "invalid_request_error", "code": "invalid_encrypted_content",
                "message": "The encrypted content could not be verified."}})
        if reject and len(requests) == 1:
            return httpx.Response(400, request=request, json={"error": {
                "type": "invalid_request_error", "message": "Unknown parameter: 'context_management'"}})
        output = [{"type": "message", "role": "assistant", "id": "msg_1", "status": "completed",
                   "content": [{"type": "output_text", "text": "OK", "annotations": []}]}]
        event = {"type": "response.completed", "sequence_number": 1, "response": {
            "id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
            "output": output, "model": body["model"], **(outcome or {})}}
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                              content="".join("data: " + json.dumps(e) + "\n\n" for e in [
                                  {"type": "response.output_text.delta", "delta": "OK", "item_id": "msg_1",
                                   "output_index": 0, "content_index": 0, "sequence_number": 0},
                                  *({"type": "response.output_item.done", "item": item, "output_index": i,
                                     "sequence_number": i + 1} for i, item in enumerate(event["response"]["output"])),
                                  {**event, "sequence_number": len(event["response"]["output"]) + 1}]))

    monkeypatch.setattr(httpx.Client, "send", send)
    return requests


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("kind", [None, "internal_notification", "async_delegation_complete", "process_complete"])
def test_offline_checkpoint_turn_uses_origin_not_notice_text(tmp_path, monkeypatch, kind, native):
    from tests.agent.test_native_compaction_summary_retention import _history_rows, _HISTORY

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    requests = _offline_responses(monkeypatch)
    agent.codex_responses_native_compaction = native
    history = _history_rows(_HISTORY)[:-1]
    history[-1] = _checkpoint_history(agent.model)[-1]
    result = agent.run_conversation("CURRENT_EVENT", conversation_history=history, persist_user_display_kind=kind)
    if kind != "internal_notification":
        assert not agent.context_compressor.awaiting_real_usage_after_compression
    if kind == "internal_notification":
        assert not requests and result["api_calls"] == 0
        assert "awaiting" in result["final_response"]
    else:
        assert result["final_response"] == "OK"
        assert len(requests) == 1
        assert (requests[0]["input"][0].get("type") == "compaction") is native
        assert str(requests[0]["input"]).count("CURRENT_EVENT") == 1


@pytest.mark.parametrize("cause", ["overflow", "ambiguous"])
def test_offline_blocked_projection_reuses_intact_history(tmp_path, monkeypatch, cause):
    from tests.agent.test_native_compaction_summary_retention import (
        _HISTORY, _SUMMARY_END_MARKER, _standalone_summary_content,
    )

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    agent.context_compressor.context_length = 272000
    requests = _offline_responses(monkeypatch)
    history = _checkpoint_history(agent.model)
    body = _HISTORY + "中" * 68000 + " IMPORTANT_END"
    if cause == "ambiguous":
        body += _SUMMARY_END_MARKER
    history[1]["content"] = _standalone_summary_content(body)
    result = agent.run_conversation("NEW_INSTRUCTION", conversation_history=history)
    assert result["final_response"] == "OK" and len(requests) == 1
    wire = requests[0]["input"]
    assert not any(item.get("type") == "compaction" for item in wire)
    texts = [part.get("text") for item in wire for part in item.get("content", []) if isinstance(part, dict)]
    assert history[1]["content"] in texts and texts.count("NEW_INSTRUCTION") == 1
    assert history[-1]["codex_reasoning_items"][0]["encrypted_content"] == "sealed"


@pytest.mark.parametrize("cause", ["reject", "encrypted", "foreign", "disabled", "empty", "blank"])
def test_offline_plaintext_pressure_rechecks_before_send(tmp_path, monkeypatch, cause):
    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    agent.context_compressor.context_length = 32000
    requests = _offline_responses(monkeypatch, reject=cause if cause in ("reject", "encrypted") else False)
    history = _checkpoint_history("other" if cause == "foreign" else agent.model)
    if cause in ("empty", "blank"):
        history[-1]["codex_reasoning_items"][0]["encrypted_content"] = "" if cause == "empty" else "  "
    if cause == "disabled":
        agent.codex_responses_native_compaction = False
    history[1]["content"] = "discardable " * 16000
    # A tiny transcript has no compressible middle. Do not send a known oversized retry.
    result = agent.run_conversation("NEW_INSTRUCTION", conversation_history=history)
    assert len(requests) == int(cause in ("reject", "encrypted"))
    assert result["failed"] and result["failure_retryable"] is False
    assert "NEW_INSTRUCTION" in str(result["messages"])
    from gateway.run_turn_context_overflow import is_context_overflow_failure_result
    assert not is_context_overflow_failure_result(result, len(history))  # no gateway reset/retry
    assert not agent.context_compressor.awaiting_real_usage_after_compression


def test_offline_rejected_checkpoint_compresses_once_before_retry(tmp_path, monkeypatch):
    from agent import context_compressor

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    agent.context_compressor.context_length = 64000
    requests = _offline_responses(monkeypatch, reject=True)
    summaries = []

    def summarize(**kwargs):
        summaries.append(kwargs["messages"])
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    history = _checkpoint_history(agent.model)
    history[2:2] = [m for i in range(30) for m in (
        {"role": "user", "content": f"review {i}"},
        {"role": "assistant", "content": f"report {i}" + " abc" * 3500},
    )]
    result = agent.run_conversation("NOW_ONLY", conversation_history=history)
    assert result["final_response"] == "OK"
    assert len(summaries) == 1 and len(requests) == 2
    assert requests[0]["input"][0]["type"] == "compaction"
    assert "context_management" not in requests[1]
    assert str(requests[1]["input"]).count("NOW_ONLY") == 1
    assert "report 15" not in str(requests[1]["input"])



@pytest.mark.parametrize("cause", ["reject", "encrypted", "switch"])
def test_offline_small_plaintext_retry_uses_canonical_handoff(tmp_path, monkeypatch, cause):
    from tests.agent.test_native_compaction_summary_retention import _HISTORY, _SUMMARY_END_MARKER, _history_rows

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    requests = _offline_responses(monkeypatch, reject=cause if cause != "switch" else False)
    history = _history_rows(_HISTORY + " CANONICAL_HANDOFF")[:-1]
    history[-1] = _checkpoint_history(agent.model)[-1]
    history[2]["codex_message_items"] = [{"role": "assistant", "type": "message", "content": [
        {"type": "output_text", "text": "STALE_HANDOFF " + _SUMMARY_END_MARKER}]}]
    if cause == "switch":
        agent.switch_model("gpt-5.6", "openai-codex", api_key="test-key", base_url=_CODEX,
                           api_mode="codex_responses")
    result = agent.run_conversation("NEW_INSTRUCTION", conversation_history=history)
    assert result["final_response"] == "OK"
    assert len(requests) == (1 if cause == "switch" else 2)
    wire = requests[-1]["input"]
    assert not any(item.get("type") == "compaction" for item in wire)
    assert str(wire).count("NEW_INSTRUCTION") == str(wire).count("CANONICAL_HANDOFF") == 1
    assert "STALE_HANDOFF" not in str(wire)
    assert not agent.context_compressor.awaiting_real_usage_after_compression


def test_recovery_warning_allows_a_new_turn_in_the_same_session(tmp_path, monkeypatch):
    from agent.i18n import t

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    session = agent.session_id
    requests = _offline_responses(monkeypatch)
    history = _checkpoint_history("other")
    history[1]["content"] = "discardable " * 16000
    agent.context_compressor.context_length = 32000
    blocked = agent.run_conversation("BLOCKED_ASK", conversation_history=history)
    assert blocked["failed"] and not requests
    assert blocked["final_response"] == t("context_recovery.no_room", lang="ru")
    # The original transcript still needs room; do not drop it to force a send.
    agent.context_compressor.context_length = 272000
    resumed = agent.run_conversation("CLARIFIED_ASK", conversation_history=blocked["messages"])
    assert agent.session_id == session and resumed["final_response"] == "OK"
    assert len(requests) == 1
    wire = requests[0]["input"]
    assert str(wire).count("CLARIFIED_ASK") == 1 and "CLARIFIED_ASK" in str(wire[-1])
    assert str(wire).count("BLOCKED_ASK") <= 1


@pytest.mark.parametrize("outcome", ["absent", "reject", "checkpoint", "timeout", "cancel", "switch"])
def test_automatic_native_gets_one_wire_attempt_before_local(tmp_path, monkeypatch, outcome):
    import httpx
    from agent import context_compressor
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("compression:\n  threshold: 0.5\n", encoding="utf-8")
    agent = AIAgent(
        model="gpt-6.3-astra", provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=[],
    )
    agent.context_compressor.context_length = 128000
    threshold = agent.context_compressor.threshold_tokens
    events = []

    def summarize(**kwargs):
        events.append("local")
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    def respond(body):
        events.append("wire")
        if len(events) == 2 and outcome == "cancel":
            agent.interrupt(hard_cancel=True)
            raise httpx.ReadTimeout("cancelled")
        if len(events) == 2 and outcome == "timeout":
            raise httpx.ReadTimeout("provider timed out")
        if len(events) == 2 and outcome == "reject":
            return httpx.Response(400, json={"error": {
                "type": "invalid_request_error", "message": "Unknown parameter: 'context_management'"}})
        prompt = threshold - 500 if len(events) == 1 else threshold + 1000
        if len(events) > 2:
            prompt = 18000
        result = {"usage": {"input_tokens": prompt, "output_tokens": 2, "total_tokens": prompt + 2}}
        if len(events) == 2 and outcome == "checkpoint":
            result["output"] = [{"type": "compaction", "id": "cmp_new", "encrypted_content": "sealed"},
                                {"type": "message", "role": "assistant", "id": "msg_1", "status": "completed",
                                 "content": [{"type": "output_text", "text": "OK", "annotations": []}]}]
        return result

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    requests = _offline_responses(monkeypatch, on_request=respond)
    history = [m for i in range(30) for m in (
        {"role": "user", "content": f"review {i}"},
        {"role": "assistant", "content": f"report {i}" + " abc" * 900},
    )]
    first = agent.run_conversation("SEED", conversation_history=history)
    assert events == ["wire"] and agent.context_compressor.last_real_prompt_tokens == threshold - 500
    second = agent.run_conversation("NEW_ASK" + " abc" * 1500, conversation_history=first["messages"])
    assert events[:2] == ["wire", "wire"]
    assert requests[1]["context_management"] == requests[0]["context_management"]
    assert str(requests[1]["input"]).count("NEW_ASK") == 1
    if outcome == "cancel":
        assert second["interrupted"] and len(requests) == 2
        agent.clear_interrupt()
    else:
        assert second["final_response"] == "OK"
    if outcome == "switch":
        agent.switch_model("gpt-5.6", "openai-codex", api_key="test-key", base_url=_CODEX,
                           api_mode="codex_responses")
        agent.context_compressor.context_length = 128000
    if outcome not in ("reject", "timeout"):
        if outcome == "checkpoint":
            assert "sealed" in str(second["messages"])
        third = agent.run_conversation("FOLLOW_UP", conversation_history=second["messages"])
        assert third["final_response"] == "OK"
    if outcome == "checkpoint":
        assert events == ["wire"] * 3
        assert requests[-1]["input"][0]["type"] == "compaction"
        from agent.compaction.turn.grace import proposal
        assert proposal(agent, threshold, third["messages"])  # provider confirmed room on replay
    else:
        assert events == ["wire", "wire", "local", "wire"]
        assert ("context_management" in requests[-1]) == (outcome != "reject")


def test_native_grace_requires_real_growth_and_final_wire_room(tmp_path, monkeypatch):
    from agent.compaction.context_accounting import capture_usage_anchor
    from agent.compaction.turn.grace import proposal
    from agent.compaction.modes.native import resolve_compact_threshold

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    cc = agent.context_compressor
    cc.context_length = 900000
    cc.threshold_tokens = 540000
    assert proposal(agent, 540001, []) is None  # explicit native threshold
    agent.codex_responses_compact_threshold = None
    assert proposal(agent, 539999, []) is None
    offer = proposal(agent, 540000, [])
    assert offer.limit == 594000
    assert offer.server_trigger == resolve_compact_threshold(None, 540000) == 531808
    assert proposal(agent, offer.limit, [])
    assert proposal(agent, offer.limit + 1, []) is None
    body = {"model": agent.model, "input": [{"role": "user", "content": "small"}],
            "context_management": [{"type": "compaction", "compact_threshold": offer.server_trigger}]}
    assert offer.admits(agent, body, 358976)
    assert not offer.admits(agent, body, 358977)
    assert not offer.admits(agent, {**body, "tools": [{"description": "中" * 800000}]}, 4096)
    from agent.compaction.context_accounting import image_cost_context
    image = {"type": "input_image", "image_url": "https://example.invalid/image"}
    with image_cost_context(700):
        media = {**body, "input": [{"role": "user", "content": [image] * 850}]}
        assert not offer.admits(agent, media, 4096)
    assert not offer.admits(agent, {**body, "context_management": None}, 4096)
    assert not offer.admits(agent, {**body, "model": "different"}, 4096)
    rows = [{"role": "user", "content": "inspect"}]
    for previous in (525000, 540001, 600000):
        agent._usage_anchor = capture_usage_anchor(previous, 645000 - previous, rows)
        priced = proposal(agent, 645000, rows)
        assert priced and priced.admits(agent, body, 32000)
        assert not priced.admits(agent, body, 254000)
        assert not priced.admits(agent, {**body, "extra_body": {"schema": "中" * 950000}}, 4096)
        assert proposal(agent, 645001, rows) is None
        agent._usage_anchor = None
        assert not priced.admits(agent, body, 32000)
    agent._usage_anchor = capture_usage_anchor(525000, 120000, rows)
    del agent._usage_anchor["prompt_tokens"]
    assert proposal(agent, 645000, rows) is None
    agent._usage_anchor = capture_usage_anchor(525000, 400000, rows)
    assert proposal(agent, 925000, rows) is None
    agent._usage_anchor = capture_usage_anchor(535000, 70000, rows)
    rows.extend([{"role": "assistant", "content": "working"}, {"role": "tool", "content": "large" * 50000}])
    from agent.compaction.context_accounting import anchored_context_tokens
    pressure = anchored_context_tokens(rows, agent._usage_anchor)
    assert pressure > offer.limit and proposal(agent, pressure, rows)
    assert proposal(agent, pressure, rows[:-1]) is None
    cc.threshold_tokens = 270000
    assert proposal(agent, 270000, []).limit == 297000
    cc.threshold_tokens = 540000
    cc.threshold_tokens_cap = 540000
    assert proposal(agent, 540000, []) is None
    cc.threshold_tokens_cap = None
    agent.compression_checkpoint_required = True
    assert proposal(agent, 540000, []) is None
    agent.compression_checkpoint_required = False
    agent._interrupt_requested = True
    assert proposal(agent, 540000, []) is None
    agent._interrupt_requested = False
    agent.codex_responses_native_compaction = False
    assert proposal(agent, 540000, []) is None
    agent.codex_responses_native_compaction = "auto"
    cc.context_length = 545119
    assert proposal(agent, 540000, []) is None
    cc.context_length = 0
    assert not offer.admits(agent, body, 4096)
    agent.api_mode = "codex_app_server"
    assert proposal(agent, 540000, []) is None


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("cause", ["large_ask", "foreign", "encrypted", "reject"])
def test_recovery_closes_failed_ask_without_replaying_it(tmp_path, monkeypatch, durable, cause):
    from hermes_state import SessionDB
    from run_agent import AIAgent
    from agent.model_metadata import estimate_request_tokens_rough
    from session_rules.turns import FAILED_TURN_DISPLAY_KIND

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = SessionDB(tmp_path / "state.db") if durable else None
    session = "blocked-turn"
    agent = AIAgent(
        model="gpt-6.3-astra", provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=[], session_db=db, session_id=session,
    )
    agent.context_compressor.context_length = 32000
    requests = _offline_responses(monkeypatch, reject=cause if cause in ("encrypted", "reject") else False)
    history = _checkpoint_history("other" if cause == "foreign" else agent.model)
    history[0]["content"] = "PRIOR_CONSTRAINT"
    ask = "BLOCKED_TASK NEVER_SEND"
    if cause == "large_ask":
        ask += " x" * 77000
    else:
        history[1]["content"] = "discardable " * 16000
    if db:
        db.create_session(session, "cli", model=agent.model)
        for row in history:
            db.append_message(session, **row)
        history = db.get_messages_as_conversation(session)
    try:
        result = agent.run_conversation(ask, conversation_history=history)
        assert result["failed"] and result["failure_reason"] == "context_recovery"
        assert len(requests) == int(cause in ("encrypted", "reject"))
        for index in range(4):
            history = db.get_messages_as_conversation(session) if db else result["messages"]
            assert any(ask == m.get("content") for m in history)
            assert any(m.get("display_kind") == FAILED_TURN_DISPLAY_KIND for m in history)
            count = len(requests)
            new = f"NEW_TOPIC_{index}"
            result = agent.run_conversation(new, conversation_history=history)
            assert agent.session_id == session and result["final_response"] == "OK"
            assert len(requests) == count + 1
            body = requests[-1]
            wire = body["input"]
            assert new in str(wire[-1]) and str(wire).count(new) == 1
            assert "BLOCKED_TASK" not in str(wire) and "NEVER_SEND" not in str(wire)
            if cause != "large_ask":
                assert "PRIOR_CONSTRAINT" in str(wire) and "sealed" not in str(wire)
            assert estimate_request_tokens_rough(wire, system_prompt=body.get("instructions", ""),
                                                 tools=body.get("tools")) + 5120 <= 32000
    finally:
        if db:
            db.close()


def test_native_grace_crossing_with_a_real_tool_result(tmp_path, monkeypatch):
    import json
    from agent import context_compressor
    from agent.model_metadata import estimate_messages_tokens_rough
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sample = tmp_path / "sample.txt"
    sample.write_text("".join(f"SAMPLE_{i}: " + " data" * 20 + "\n" for i in range(390)), encoding="utf-8")
    agent = AIAgent(
        model="gpt-6.3-astra", provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=["file"],
    )
    agent.context_compressor.context_length = 128000
    threshold = agent.context_compressor.threshold_tokens
    events = []

    def respond(body):
        events.append("wire")
        if len(events) == 1:
            return {
                "usage": {"input_tokens": threshold - 500, "output_tokens": 100, "total_tokens": threshold - 400},
                "output": [{"type": "function_call", "id": "fc_one", "call_id": "call_one", "name": "read_file",
                            "arguments": json.dumps({"path": str(sample)}), "status": "completed"}],
            }
        return {}

    def summarize(**kwargs):
        events.append("local")
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    requests = _offline_responses(monkeypatch, on_request=respond)
    history = [m for i in range(30) for m in (
        {"role": "user", "content": f"review {i}"},
        {"role": "assistant", "content": f"report {i}" + " abc" * 900},
    )]
    result = agent.run_conversation("READ_SAMPLE", conversation_history=history)
    assert result["final_response"] == "OK" and events == ["wire", "wire"]
    assert requests[0]["context_management"] == requests[1]["context_management"]
    tool_rows = [m for m in result["messages"] if m.get("role") == "tool"]
    assert len(tool_rows) == 1 and "SAMPLE_389" in str(requests[1]["input"])
    assert estimate_messages_tokens_rough(tool_rows) - 400 > threshold // 10
    assert "report 15" in str(requests[1]["input"])


@pytest.mark.parametrize("kind", ["kanban", "diagnostic", "cron_run", "delegation"])
@pytest.mark.parametrize("local", [True, False])
def test_admitted_wake_with_checkpoint(tmp_path, monkeypatch, kind, local):
    import asyncio
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.response_filters import display_kind_for_event, display_metadata_for_event
    from gateway.run_notifications import _watch_notification_metadata
    from gateway.wake import deliver_wake

    source = SimpleNamespace(platform=Platform.LOCAL if local else Platform.TELEGRAM)
    events = []

    async def accept(event):
        events.append(event)
        event._gateway_accepted = True

    if kind == "kanban":
        adapter = SimpleNamespace(supports_async_delivery=True, handle_message=accept)
        asyncio.run(deliver_wake(adapter, text="CURRENT_EVENT", source=source))
        event, = events
    else:
        result = {"type": "async_delegation", "role": kind, "task_failure_notice": kind == "diagnostic"}
        event = MessageEvent(text="CURRENT_EVENT", source=source, internal=True,
                             metadata=_watch_notification_metadata(result, source))
        event.set_turn_origin("delegation_result")
    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    requests = _offline_responses(monkeypatch)
    answer = agent.run_conversation(
        event.text, conversation_history=_checkpoint_history(agent.model),
        persist_user_display_kind=display_kind_for_event(event),
        persist_user_display_metadata=display_metadata_for_event(event),
    )
    if kind in ("kanban", "delegation"):
        assert answer["final_response"] == "OK" and len(requests) == 1
        assert requests[0]["input"][0]["type"] == "compaction"
        assert str(requests[0]["input"]).count("CURRENT_EVENT") == 1
    else:
        assert answer["api_calls"] == 0 and not requests


@pytest.mark.parametrize("inflate", ["input", "cap", "neither"])
def test_checkpoint_prices_the_post_middleware_body(tmp_path, monkeypatch, inflate):
    from hermes_cli import middleware

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    agent.context_compressor.context_length = 32000
    requests = _offline_responses(monkeypatch)
    attempts = []

    def extend(body, **kwargs):
        attempts.append(body)
        item = {"type": "message", "role": "developer", "content": [
            {"type": "input_text", "text": "system " * (23000 if inflate == "input" else 1000)}]}
        payload = {**body, "input": [body["input"][0], item, *body["input"][1:]]}
        if inflate == "cap":
            payload["extra_body"] = {**payload.get("extra_body", {}), "max_output_tokens": 31000}
        return SimpleNamespace(payload=payload, original_payload=body, trace=[])

    monkeypatch.setattr(middleware, "apply_llm_request_middleware", extend)
    result = agent.run_conversation("CURRENT", conversation_history=_checkpoint_history(agent.model))
    assert attempts[0]["input"][0]["type"] == "compaction"
    if inflate == "neither":
        assert result["final_response"] == "OK" and len(requests) == 1
        assert requests[0]["input"][1]["role"] == "developer"
    else:
        assert not requests and result["failure_reason"] == "context_recovery"
        assert result["failure_retryable"] is False


@pytest.mark.parametrize("newer", [False, True])
def test_rejected_checkpoint_does_not_return_after_successful_retry(tmp_path, monkeypatch, newer):
    from contextlib import closing
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    session = "rejected-replay"
    scope = profile_scope(home=tmp_path)
    requests = _offline_responses(monkeypatch, reject="encrypted")
    for turn in range(2):
        with closing(open_persistence(scope)) as db:
            agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, persistence=db, session_id=session)
            if not turn:
                seed_session(db, session, "cli")
                initial = _checkpoint_history(agent.model)
                if newer:
                    initial[-1]["codex_reasoning_items"][0]["encrypted_content"] = "replacement"
                seed_messages(db, session, *initial)
            history = conversation(db, session)
            if newer and not turn:  # stale reader: the durable row already holds another checkpoint
                history[-1]["codex_reasoning_items"][0]["encrypted_content"] = "sealed"
            result = agent.run_conversation(f"new-{turn}", conversation_history=history)
            assert result["final_response"] == "OK"
    assert len(requests) == 3 and "sealed" in str(requests[0]["input"])
    assert "sealed" not in str(requests[1:])
    assert "new-1" in str(requests[-1]["input"][-1])
    assert ("replacement" in str(requests[-1]["input"])) is newer


def test_blank_checkpoint_does_not_activate_a_notice(tmp_path, monkeypatch):
    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    requests = _offline_responses(monkeypatch)
    history = _checkpoint_history(agent.model)
    history[-1]["codex_reasoning_items"][0]["encrypted_content"] = "  "
    result = agent.run_conversation("CURRENT_EVENT", conversation_history=history,
                                    persist_user_display_kind="internal_notification")
    assert not requests and result["api_calls"] == 0
    assert "awaiting" in result["final_response"]


def _gateway_effects(result, ask):
    import asyncio
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    effects = []

    class Sink(GatewayTurnPersistenceMixin):
        def _hmwa_defer_exhaustion_reset(self, *args):
            return False

        async def _hmwa_rotate_exhausted_session(self, *args):
            effects.append("rotate")
            return SimpleNamespace(session_id="new")

        def _pending_event_audio_paths(self, *args):
            return []

        def _hmwa_fresh_session_has_pending_input(self, *args):
            return False

        def _delivery_adapter_for(self, source):
            return SimpleNamespace(_pending_messages={})

        def _session_state(self, key):
            return SimpleNamespace(persistent=SimpleNamespace(exhaustion_replayed=""))

        def _requeue_event_at_front(self, key, event, adapter):
            effects.append(event.text)

    source = SimpleNamespace(platform=Platform.TELEGRAM)
    event = MessageEvent(text=ask, source=source, message_type=MessageType.TEXT, internal=False, message_id="m1")
    asyncio.run(Sink()._hmwa_compression_exhaustion_reset(
        result, result.get("final_response", ""), SimpleNamespace(session_id="old"), "key", source, event))
    return effects


@pytest.mark.parametrize("case", [
    "stale_url", "exhausted",
    "pressure", "overflow", "again", "bad", "timeout", "cancel", "foreign", "off", "stale", "shorter", "ambiguous",
    "late", "late_pressure", "inline", "again_pressure", "late_input", "unfit_wire", "oversized",
    "wire_retry", "relay_client", "explicit", "rejected", "bad_tool",
])
def test_completed_prefix_before_local(tmp_path, monkeypatch, case):
    import httpx
    from agent import context_compressor

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    agent.codex_responses_compact_threshold = None
    agent.context_compressor.context_length = 128000
    if case == "off":
        agent.codex_responses_native_compaction = False
    if case == "relay_client":
        agent.client.base_url = "https://relay.invalid/v1/"
    if case == "explicit":
        agent.codex_responses_compact_threshold = 2048
    if case in ("exhausted", "again", "late", "late_pressure", "again_pressure", "unfit_wire", "wire_retry"):
        agent.max_compression_attempts = 1
    if case == "shorter":
        agent.context_compressor.context_length = 32000
    if case == "inline":
        agent.context_compressor.context_length = 900000
        agent.context_compressor.threshold_tokens = 540000
    if case in ("late", "late_pressure", "late_input", "unfit_wire", "wire_retry"):
        from hermes_cli import middleware

        def increase_reserve(body, **kwargs):
            changed = dict(body)
            if body["input"][0].get("type") == "compaction":
                if case == "late_input":
                    changed["input"] = body["input"][:-1]
                elif case not in ("unfit_wire", "wire_retry"):
                    changed["max_output_tokens"] = 127000
            elif case in ("unfit_wire", "wire_retry") and not events:
                changed["max_output_tokens"] = 127000
            return SimpleNamespace(payload=changed, original_payload=body, trace=[])

        monkeypatch.setattr(middleware, "apply_llm_request_middleware", increase_reserve)
    events = []
    local_inputs = []

    def summarize(**kwargs):
        events.append("local")
        local_inputs.append(str(kwargs["messages"]))
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    def respond(body):
        if body["input"][-1].get("type") == "compaction_trigger":
            events.append("compact")
            if case == "cancel":
                agent.interrupt(hard_cancel=True)
            if case == "stale_url":
                agent.client.base_url = "https://changed.invalid/v1"
            if case == "stale":
                agent._route_visit = getattr(agent, "_route_visit", 0) + 1
            if case == "timeout":
                raise httpx.ReadTimeout("compact stalled")
            if case == "bad":
                return {}
            if case == "rejected":
                return httpx.Response(400, json={"error": {"code": "unknown_parameter", "message": "bad trigger"}})
            if case == "bad_tool":
                return {"output": [{"type": "function_call", "call_id": "call_no", "name": "read_file", "arguments": "{}"},
                                   {"type": "compaction", "id": "cmp_new", "encrypted_content": "sealed"}]}
            if case == "oversized":
                return {"model": body["model"], "output": [{"type": "compaction", "id": "cmp_new",
                        "encrypted_content": "sealed" * 200000}]}
            return {"model": "other" if case == "foreign" else body["model"],
                    "output": [{"type": "compaction", "id": "cmp_new", "encrypted_content": "sealed"}]}
        if case == "inline" and not events:
            events.append("seed")
            return {"usage": {"input_tokens": 600000, "output_tokens": 2, "total_tokens": 600002}}
        if case in ("pressure", "late_pressure", "again_pressure") and not events:
            events.append("seed")
            return {"usage": {"input_tokens": 123000, "output_tokens": 2, "total_tokens": 123002}}
        if (not events or case == "exhausted" or case == "wire_retry" and events == ["compact"]
                or case in ("again", "again_pressure") and events in (["overflow", "compact"], ["seed", "compact"])):
            events.append("overflow")
            return httpx.Response(400, json={"error": {"type": "invalid_request_error",
                "code": None if case == "ambiguous" else "context_length_exceeded",
                "message": "This model's maximum context length was exceeded."}})
        events.append("answer")
        return {}

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    requests = _offline_responses(monkeypatch, on_request=respond)
    history = [m for i in range(30) for m in (
        {"role": "user", "content": f"review {i}" + ("; never publish" if i == 0 else "")},
        {"role": "assistant", "content": f"report {i}" + " abc" * 900},
    )]
    if case == "overflow":
        history[-1:-1] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_archive", "type": "function",
                "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_archive", "content": "OLD_TOOL"},
            {"role": "user", "display_kind": "steer", "content": "STEER_ONLY: do not upload"},
        ]
    if case in ("pressure", "late_pressure", "inline", "again_pressure"):
        history = agent.run_conversation("SEED", conversation_history=history)["messages"]
    ask = "NEW_ASK" + " abc" * (45000 if case == "inline" else 2500)
    result = agent.run_conversation(ask, conversation_history=history)
    expected = {
        "late_pressure": ["seed", "compact", "local", "answer"],
        "again_pressure": ["seed", "compact", "overflow", "local", "answer"],
        "unfit_wire": ["compact", "answer"],
        "wire_retry": ["compact", "overflow", "local", "answer"],
        "relay_client": ["overflow", "local", "answer"],
        "explicit": ["overflow", "local", "answer"],
        "inline": ["seed", "answer"],
        "pressure": ["seed", "compact", "answer"],
        "shorter": ["compact", "answer"],
        "overflow": ["overflow", "compact", "answer"],
        "again": ["overflow", "compact", "overflow", "local", "answer"],
        "cancel": ["overflow", "compact"],
        "stale": ["overflow", "compact"],
        "stale_url": ["overflow", "compact"],
        "exhausted": ["overflow", "compact", "overflow", "local", "overflow"],
        "off": ["overflow", "local", "answer"],
        "ambiguous": ["overflow", "local", "answer"],
    }.get(case, ["overflow", "compact", "local", "answer"])
    assert events == expected, (events, result.get("error"))
    if "compact" in events:
        from agent.compaction.turn.grace import fits, wire_tokens

        index = events.index("compact")
        trigger = requests[index]
        assert fits(agent, wire_tokens(trigger))
        assert "NEW_ASK" not in str(trigger)
        assert not {"context_management", "tools", "tool_choice"}.intersection(trigger)
        assert ("report 29" in str(trigger)) == (case != "shorter")
    if case == "exhausted":
        assert result["compression_exhausted"] and _gateway_effects(result, ask) == ["rotate", ask]
        return
    if case in ("cancel", "stale", "stale_url"):
        assert _gateway_effects(result, ask) == []
        assert not result.get("compression_exhausted")
        if case != "cancel":
            assert result["turn_exit_reason"] == "context_recovery_blocked" and not result["failure_retryable"]
        assert result.get("interrupted") or result.get("failed")
        assert "sealed" not in str(result["messages"])
        return
    assert result["final_response"] == "OK"
    if case in ("pressure", "overflow", "again", "shorter"):
        replay = requests[index + 1]["input"]
        assert replay[0]["encrypted_content"] == "sealed"
        assert str(replay).count(ask) == 1 and str(replay).count("never publish") == 1
        assert "report 0" not in str(replay)
        if case == "overflow":
            assert str(trigger).count("call_archive") == 2 and "OLD_TOOL" in str(trigger)
            assert str(replay).count("STEER_ONLY: do not upload") == 1
        if case == "shorter":
            assert "report 29" in str(replay)
        if case != "again":
            assert "report 0" in str(result["messages"])
    if "local" in expected:
        assert "sealed" not in str(requests[-1])
        # Local compaction keeps the head and tail verbatim. Its summary
        # request must still receive the original middle, not the checkpoint.
        assert "report 10" in local_inputs[0] and "sealed" not in local_inputs[0]


@pytest.mark.parametrize("handoff", [
    "rollback", "lease", "stop", "dual_rollback", "dual_lease", "busy", "unread", "cooldown",
])
def test_prefix_rollback_loses_generation(tmp_path, monkeypatch, handoff):
    """A successor or failed durable admission prevents local retry after rollback."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing, nullcontext
    from contextvars import Context
    from copy import deepcopy

    import httpx
    from agent import context_compressor
    from agent.compaction import conversation_compression
    from agent.compaction.attempt import _working_attempt_is_current
    from agent.compaction.persistence import store
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    sid, ask = "prefix-race", "FRESH PRIVATE_TAIL NEVER_SEND"
    scope = profile_scope(home=tmp_path)
    calls, commits, boundaries, entries = [], [], [], []
    commit = store.commit_compaction

    def write(*args, **kwargs):
        commits.append("prefix" if "QA_SEAL" in str(args[3]) else "local")
        if len(commits) == 1:
            raise OSError("prefix write unavailable")
        return commit(*args, **kwargs)

    def respond(body):
        if not calls:
            calls.append("overflow")
            return httpx.Response(400, json={"error": {"type": "invalid_request_error",
                "code": "context_length_exceeded", "message": "This model maximum context length was exceeded."}})
        calls.append("compact")
        return {"model": body["model"], "output": [
            {"type": "compaction", "id": "cmp_new", "encrypted_content": "QA_SEAL"}]}

    def summarize(**kwargs):
        calls.append("local")
        message = SimpleNamespace(content="## Completed Actions\nSUCCESSOR_ONLY reviewed archive. " * 12)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    requests = _offline_responses(monkeypatch, on_request=respond)
    monkeypatch.setattr(store, "commit_compaction", write)
    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    with closing(open_persistence(scope)) as db:
        seed_session(db, sid, "cli", title="Race fixture")
        rows = [row for i in range(23) for row in (
            {"role": "user", "content": str(i)}, {"role": "assistant", "content": "abc " * 850})]
        seed_messages(db, sid, *rows)
        agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, persistence=db, session_id=sid)
        agent.context_compressor.context_length = 128000
        agent.codex_responses_compact_threshold = None
        agent.event_callback = lambda name, data: boundaries.append(name)
        work = agent._compress_context
        acquire = conversation_compression._acquire_compression_lease
        restored, saved = [], []
        dual = handoff.startswith("dual_")
        refused = handoff in ("busy", "unread", "cooldown")

        def unreadable(*args, **kwargs):
            from persistence.core.errors import TransientStoreError
            raise TransientStoreError("durable read unavailable")

        def succeed():
            messages, system, tokens, generation = restored
            owner, compress = agent, work
            with closing(open_persistence(scope)) if dual else nullcontext(db) as other:
                if dual:
                    owner = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, persistence=other, session_id=sid)
                    assert owner._session_db is not agent._session_db
                    owner.context_compressor.context_length = 128000
                    owner.codex_responses_compact_threshold = None
                    owner.event_callback = agent.event_callback
                    compress = owner._compress_context
                    messages = conversation(other, sid)
                    assert len(messages) == 47 and str(messages).count(ask) == 1
                with ThreadPoolExecutor(1) as pool:
                    winner, _ = pool.submit(Context().run, compress, deepcopy(messages), system,
                                            approx_tokens=tokens, trigger="pre_api", bypass_cooldown=True).result()
                assert owner._last_compression_outcome.status == "committed"
                saved.extend(deepcopy(conversation(other, sid)))
            assert _working_attempt_is_current(agent.context_compressor, generation) is dual
            assert len(winner) < len(messages) and "SUCCESSOR_ONLY" in str(winner)
            assert "SUCCESSOR_ONLY" in str(conversation(db, sid))

        def between(messages, system, **kwargs):
            entries.append(kwargs["trigger"])
            result = work(messages, system, **kwargs)
            if not restored and commits == ["prefix"]:
                assert result[0] is messages
                restored.extend((messages, system, kwargs["approx_tokens"],
                                 agent.context_compressor._compression_working_attempt_generation))
                if handoff == "busy":
                    assert db.coordination.try_acquire_compression_lock(session_id=sid, holder="busy", ttl_seconds=60)
                elif handoff == "unread":
                    monkeypatch.setattr(type(db.messages), "read_transcript", unreadable)
                elif handoff == "cooldown":
                    monkeypatch.setattr(type(db.messages), "read_compression_cooldown_snapshot", unreadable)
                elif not handoff.endswith("lease"):
                    succeed()
                if handoff == "stop":
                    agent.interrupt(hard_cancel=True)
            return result

        def at_lease(*args, **kwargs):
            if handoff.endswith("lease") and restored and kwargs["attempt"].seed["trigger_source"] == "overflow":
                succeed()
            return acquire(*args, **kwargs)

        monkeypatch.setattr(agent, "_compress_context", between)
        monkeypatch.setattr(conversation_compression, "_acquire_compression_lease", at_lease)
        result = agent.run_conversation(ask, conversation_history=conversation(db, sid))
        assert entries == ["overflow"] * (2 if dual or refused or handoff == "lease" else 1)
        if refused:
            assert calls == ["overflow", "compact"] and commits == ["prefix"]
            assert _gateway_effects(result, ask) == [] and not result.get("compression_exhausted")
            if handoff != "busy":
                assert result["turn_exit_reason"] == "context_recovery_blocked"
            else:
                assert result["compression_deferred"]
            return
        assert calls == ["overflow", "compact", "local"] and commits == ["prefix", "local"]
        if dual:
            assert agent._last_compression_outcome is None
        else:
            assert agent._last_compression_outcome.status == "committed"
        assert len(requests) == 2 and requests[1]["input"][-1]["type"] == "compaction_trigger"
        assert ask not in str(requests[1]) and boundaries.count("session:compress") == 1
        assert "SUCCESSOR_ONLY" not in str(result["messages"]) and "QA_SEAL" not in str(result["messages"])
        assert _gateway_effects(result, ask) == []
        assert not result.get("compression_exhausted")
        if handoff == "stop":
            assert result["interrupted"]
        else:
            assert result["turn_exit_reason"] == "context_recovery_blocked" and not result["failure_retryable"]
    with closing(open_persistence(scope)) as db:
        after = conversation(db, sid)
        assert saved and after[:len(saved)] == saved
        stored = str(after)
        assert "SUCCESSOR_ONLY" in stored and "QA_SEAL" not in stored
        assert stored.count(ask) == stored.count("NEVER_SEND") == 1
