"""Unit tests for manual /compress native compaction via Responses compaction_trigger."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.context_compressor import ContextCompressor
from agent.native_manual_compaction import (
    NATIVE_COMPACTION_CHECKPOINT_NOTICE,
    try_native_manual_compaction,
)
from agent.transports.codex import ResponsesApiTransport


def _make_agent(
    *,
    model: str = "gpt-6.3-astra",
    provider: str = "openai-codex",
    base_url: str = "https://chatgpt.com/backend-api/codex",
    api_mode: str = "codex_responses",
    native_mode: Any = "auto",
    compression_enabled: bool = True,
    checkpoint_required: bool = False,
    compressor: Any = None,
    responses_create: Any = None,
) -> SimpleNamespace:
    if compressor is None:
        compressor = ContextCompressor(
            model=model,
            provider=provider,
            base_url=base_url,
            api_mode=api_mode,
            quiet_mode=True,
        )
    client = SimpleNamespace(
        responses=SimpleNamespace(create=responses_create or (lambda **kw: SimpleNamespace(output=[]))),
    )
    return SimpleNamespace(
        model=model,
        provider=provider,
        base_url=base_url,
        api_mode=api_mode,
        codex_responses_native_compaction=native_mode,
        codex_responses_compact_threshold=None,
        compression_enabled=compression_enabled,
        compression_checkpoint_required=checkpoint_required,
        context_compressor=compressor,
        client=client,
        tools=None,
        session_id="sess-native-manual-1",
        _cached_system_prompt="You are a helpful coding assistant.",
        _codex_reasoning_replay_enabled=True,
        _get_transport=lambda: ResponsesApiTransport(),
        _resolved_api_call_timeout=lambda: 60.0,
    )


def _sample_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Remember canary code DELTA-42 and inspect hermes_state.py."},
        {"role": "assistant", "content": "Inspecting hermes_state.py now."},
        {"role": "user", "content": "Check WAL checkpoints too."},
        {"role": "assistant", "content": "Checked WAL checkpoints."},
    ]


def test_manual_native_compaction_emits_trigger_and_stamps_checkpoint():
    captured: list[dict[str, Any]] = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="compaction",
                    id="cmp_test_1",
                    encrypted_content="enc_blob_payload_123",
                ),
            ],
        )

    agent = _make_agent(responses_create=fake_create)
    msgs = _sample_messages()

    compacted = try_native_manual_compaction(
        agent, msgs, system_message="System prompt", force=True, focus_topic=None,
    )

    assert compacted is not None
    assert len(compacted) == 2
    assert compacted[0]["role"] == "user"
    assert "DELTA-42" in compacted[0]["content"]
    assert compacted[1]["role"] == "assistant"
    assert compacted[1]["content"] == NATIVE_COMPACTION_CHECKPOINT_NOTICE
    items = compacted[1]["codex_reasoning_items"]
    assert len(items) == 1
    assert items[0]["type"] == "compaction"
    assert items[0]["encrypted_content"] == "enc_blob_payload_123"
    assert items[0]["_issuer_kind"] == "codex_backend"
    assert items[0]["_issuer_model"] == "gpt-6.3-astra"
    assert agent.context_compressor._last_compression_made_progress is True
    assert agent.context_compressor.awaiting_real_usage_after_compression is True

    assert len(captured) == 1
    sent = captured[0]
    assert "context_management" not in sent
    assert sent["stream"] is True
    assert sent["reasoning"]["effort"] == "low"
    sent_input = sent.get("input") or (sent.get("extra_body") or {}).get("input")
    assert isinstance(sent_input, list) and sent_input[-1] == {"type": "compaction_trigger"}

    # Next turn replays the stamped checkpoint cleanly onto the Responses wire.
    next_kwargs = ResponsesApiTransport().build_kwargs(
        model="gpt-6.3-astra",
        messages=[
            {"role": "system", "content": "System prompt"},
            *compacted,
            {"role": "user", "content": "What was the canary code?"},
        ],
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        is_codex_backend=True,
        context_management=[{"type": "compaction", "compact_threshold": 200_000}],
    )
    replayed_types = [item.get("type") for item in next_kwargs["input"] if isinstance(item, dict)]
    assert "compaction" in replayed_types


@pytest.mark.parametrize(
    ("kwargs", "agent_overrides"),
    [
        ({"force": False, "focus_topic": None}, {}),
        ({"force": True, "focus_topic": "focus on SQLite"}, {}),
        ({"force": True, "focus_topic": None}, {"native_mode": False}),
        ({"force": True, "focus_topic": None}, {"checkpoint_required": True}),
        ({"force": True, "focus_topic": None}, {"api_mode": "chat_completions", "provider": "nous", "base_url": "https://inference-api.nousresearch.com/v1"}),
        ({"force": True, "focus_topic": None}, {"compressor": SimpleNamespace(name="custom_engine")}),
    ],
)
def test_manual_native_compaction_skips_ineligible_calls(kwargs, agent_overrides):
    called = False

    def fake_create(**_kw):
        nonlocal called
        called = True
        return SimpleNamespace(output=[])

    agent = _make_agent(responses_create=fake_create, **agent_overrides)
    result = try_native_manual_compaction(
        agent, _sample_messages(), system_message="System prompt", **kwargs,
    )
    assert result is None
    assert called is False


def test_manual_native_compaction_falls_back_on_error_or_empty_output():
    def boom(**_kw):
        raise RuntimeError("400 unsupported compaction_trigger")

    agent_err = _make_agent(responses_create=boom)
    assert try_native_manual_compaction(
        agent_err, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None

    agent_empty = _make_agent(responses_create=lambda **_kw: SimpleNamespace(status="completed", output=[]))
    assert try_native_manual_compaction(
        agent_empty, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None


def test_manual_native_compaction_respects_hard_cancel():
    cancel = threading.Event()
    cancel.set()
    agent = _make_agent()
    with pytest.raises(AuxiliaryExplicitCancellation):
        try_native_manual_compaction(
            agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
            hard_cancel_event=cancel,
        )
