"""Gateway hygiene should price only the history the Responses route will replay."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent.model_metadata import estimate_messages_tokens_rough
from agent.compaction.context_accounting import capture_usage_anchor
from gateway.run import GatewayRunner

_MODEL = "gpt-5.6"
_ROUTE = {"provider": "openai-codex", "base_url": "https://chatgpt.com/backend-api/codex"}
_CONTEXT = 1_000
_THRESHOLD = 850


@pytest.fixture
def history():
    return [
        {"role": "assistant", "content": "x" * 6_000},
        {"role": "assistant", "content": "", "codex_reasoning_items": [{
            "type": "compaction", "encrypted_content": "blob",
            "_issuer_kind": "codex_backend", "_issuer_model": _MODEL,
        }]},
        {"role": "user", "content": "y"},
    ]


@pytest.fixture
def runner(monkeypatch):
    gateway = GatewayRunner.__new__(GatewayRunner)
    gateway._agent_cache = {}
    gateway.session_store = SimpleNamespace(persistence=None)
    gateway._session_has_compression_in_flight = AsyncMock(return_value=False)
    monkeypatch.setattr("agent.model_metadata.get_model_context_length_async", AsyncMock(return_value=_CONTEXT))
    return gateway


async def _plan(runner, history, *, compression=None, runtime=None, actual=0):
    runner._resolve_session_agent_runtime = lambda **_: (_MODEL, {**_ROUTE, **(runtime or {})})
    with patch("gateway.run._load_gateway_config", return_value={"compression": compression or {}}):
        hs = await runner._hmwa_hygiene_settings(None, "test")
    entry = SimpleNamespace(session_id="test", last_prompt_tokens=actual)
    return await runner._hmwa_hygiene_plan(hs, history, entry, "test")


def _live(**fields):
    return SimpleNamespace(**{"model": _MODEL, **_ROUTE, "api_mode": "codex_responses", **fields})


def _assert_full(plan, history):
    assert plan.approx_tokens == estimate_messages_tokens_rough(history) >= _THRESHOLD
    assert plan.needs_compress is True


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime", [{}, {"api_mode": "codex_responses"}, {"provider": None}])
async def test_only_replayed_history_counts_after_checkpoint(runner, history, runtime):
    before = deepcopy(history)
    assert estimate_messages_tokens_rough(history) > _THRESHOLD
    plan = await _plan(runner, history, runtime=runtime)
    assert plan.needs_compress is False
    assert 0 < plan.approx_tokens < _THRESHOLD // 4
    assert history == before


@pytest.mark.asyncio
async def test_no_checkpoint_keeps_original_estimate(runner, history):
    history.pop(1)
    with patch("gateway.run._cached_agent_for_hygiene") as lookup:
        _assert_full(await _plan(runner, history), history)
        lookup.assert_not_called()


@pytest.mark.asyncio
async def test_large_tail_still_compresses(runner, history):
    history.append({"role": "user", "content": "z", "api_content": "z" * 6_000})
    plan = await _plan(runner, history)
    assert _THRESHOLD <= plan.approx_tokens < estimate_messages_tokens_rough(history)
    assert plan.needs_compress is True
    assert history[-1]["content"] == "z"


@pytest.mark.asyncio
@pytest.mark.parametrize("stamp", [{"_issuer_kind": "foreign"}, {"_issuer_model": "other"}])
async def test_incompatible_checkpoint_keeps_full_history(runner, history, stamp):
    history[1]["codex_reasoning_items"][0].update(stamp)
    _assert_full(await _plan(runner, history), history)


@pytest.mark.asyncio
@pytest.mark.parametrize("compression", [
    {"checkpoint_required": True}, {"codex_responses_native": False}, {"enabled": False},
])
async def test_compression_policy_gates_replay(runner, history, compression):
    _assert_full(await _plan(runner, history, compression=compression), history)


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"_native_compaction_rejected": True},
    {"_codex_reasoning_replay_enabled": False},
    {"runtime_capabilities": {"native_compaction": False}},
    {"request_overrides": {"model": "other"}},
])
async def test_same_route_live_verdict_is_read_only(runner, history, fields):
    live = _live(**fields)
    before = deepcopy(live)
    runner._agent_cache["test"] = (live, None)
    _assert_full(await _plan(runner, history), history)
    assert live == before


@pytest.mark.asyncio
@pytest.mark.parametrize("key,route", [
    ("other", {}), ("test", {"model": "other"}), ("test", {"provider": "custom"}),
    ("test", {"base_url": "https://example.invalid"}), ("test", {"api_mode": "codex_app_server"}),
])
async def test_unrelated_live_verdict_is_ignored(runner, history, key, route):
    runner._agent_cache[key] = (_live(**route, _native_compaction_rejected=True), None)
    assert not (await _plan(runner, history)).needs_compress


@pytest.mark.asyncio
async def test_hard_limit_counts_original_rows(runner, history):
    plan = await _plan(runner, history, compression={"hygiene_hard_message_limit": len(history)})
    assert plan.msg_count == len(history)
    assert plan.approx_tokens < _THRESHOLD
    assert plan.needs_compress is True


@pytest.mark.asyncio
@pytest.mark.parametrize("actual,expected", [(0, 900), (123, 123)])
async def test_real_usage_precedes_anchor_and_anchor_precedes_projection(runner, history, actual, expected):
    anchor = capture_usage_anchor(900, 0, history)
    runner.session_store.persistence = SimpleNamespace(
        read_only=False, sessions=SimpleNamespace(get_model_config_value=lambda *_: anchor),
        messages=SimpleNamespace(read_compression_cooldown=lambda *_: None),
    )
    plan = await _plan(runner, history, actual=actual)
    assert plan.approx_tokens == expected
    assert plan.needs_compress is (expected >= _THRESHOLD)


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime", [
    {"api_mode": "codex_app_server"}, {"api_mode": "chat_completions"},
    {"base_url": "https://example.invalid/backend-api/codex"},
    {"provider": "custom", "base_url": "https://example.invalid"},
])
async def test_other_routes_keep_full_estimate(runner, history, runtime):
    _assert_full(await _plan(runner, history, runtime=runtime), history)
