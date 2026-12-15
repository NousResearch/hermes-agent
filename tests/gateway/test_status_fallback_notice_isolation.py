"""/status's next-turn route lookup never touches a pending pre-agent fallback notice.

The pending fallback (``agent.primary_auth_fallback.set_pending_fallback``) is one turn's one-shot
slot: the turn runner takes it to decide whether a LOCAL session keeps its fallback model. A /status
lookup that cleared or set that slot, even briefly, could drop a turn's notice or hand it one the
status lookup made.
"""
from unittest.mock import AsyncMock, patch

import pytest

from agent.primary_auth_fallback import set_pending_fallback, take_pending_fallback
from tests.gateway.test_status_command import _make_event
from tests.gateway.test_status_model_truth import _runner_with_old_usage


@pytest.mark.asyncio
async def test_status_lookup_leaves_another_turns_fallback_notice_untouched(tmp_path, monkeypatch):
    import gateway.run_turn_prepare as prepare
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    runner, db = _runner_with_old_usage(tmp_path)
    runner._resolve_route_context = AsyncMock(return_value=None)
    pending = ("a turn fell back", {"provider": "nous", "model": "hermes-5"})
    set_pending_fallback(*pending)
    seen = []
    real_channel_runtime = prepare._resolve_channel_runtime

    def observe(r, *a, **k):  # the slot mid-lookup, in the lookup's own context
        from agent.primary_auth_fallback import _PENDING_FALLBACK
        seen.append(_PENDING_FALLBACK.get())
        return real_channel_runtime(r, *a, **k)

    try:
        with patch("gateway.run._load_gateway_config",
                   return_value={"model": {"default": "next-model", "provider": "openrouter"}}), \
                patch("gateway.run._resolve_runtime_agent_kwargs",
                      return_value={"provider": "openrouter", "_fallback_notice": "status lookup fell back"}), \
                patch.object(prepare, "_resolve_channel_runtime", observe):
            out = await runner._handle_status_command(_make_event("/status"))
    finally:
        db.close()
    assert "next-model" in out
    assert seen == [pending]
    assert take_pending_fallback() == pending
