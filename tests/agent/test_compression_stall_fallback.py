"""Same-turn compression fallback retry is not gated by the primary's stall backoff (#112387).

The rest of the stall-fallback contract (fallback chain resolution, pinned single-use summary route, shared
deadline, hard-interrupt suppression, host-published fence, degrade without a chain) is covered by the zero-mock
properties in ``tests/agent/compaction/test_compaction_d6c_properties.py`` (group E). This test stays because the
agent-owned timeout wrap only reaches this retry with an idle window below the 300 s compression-timeout floor,
which configuration cannot express without replacing the timeout resolver: removing
``same_turn_fallback_recovery=True`` in ``runtime_bridge`` is caught here and nowhere else.
"""

from __future__ import annotations

from unittest.mock import patch

from agent.compaction.context_compressor import take_pinned_summary_route
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

CHAIN_ENTRY = {
    "provider": "custom",
    "model": "backup-summarizer",
    "base_url": "https://fallback.invalid/v1",
    "api_key": "sk-fallback",
    "timeout": 45,
}


def _patch_chain(chain):
    """Pin auxiliary.compression config without touching the real config.yaml."""
    return patch(
        "agent.auxiliary_client._get_auxiliary_task_config",
        return_value={"fallback_chain": chain},
    )


def test_same_turn_fallback_retry_is_not_gated_by_the_primary_stall_backoff(tmp_path, monkeypatch):
    """The cancelled primary worker persists ``stall_interrupted`` while the fallback retry is already
    running; that cooldown must not no-op the retry (#112387). Real AIAgent, real ``compress_context``
    and facade timeout wrap; only the summary route (``compress``) is stubbed: the primary route stalls
    silently until the host cancels its fence, the pinned fallback route returns a real compressed list."""
    import os
    import time
    from pathlib import Path

    import agent.compaction.conversation_compression as cc
    from agent.auxiliary_watchdog.interrupt import AuxiliaryExplicitCancellation

    session_id = "STALL_FALLBACK_SAME_TURN"
    db = storage_handle(Path(tmp_path))
    seed_session(db, session_id, "cli")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
            persistence=db, session_id=session_id, skip_context_files=True, skip_memory=True,
        )
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "sys"
    compressor = agent.context_compressor
    compressor.threshold_tokens = 1_000
    original = [{"role": "user", "content": f"m{i} " + "x" * 400} for i in range(20)]
    live = list(original)
    routes = []

    def fake_compress(messages, **kwargs):
        route = take_pinned_summary_route()
        routes.append((route["label"] if route else None, kwargs.get("bypass_cooldown", False)))
        if route is None:
            cancelled = getattr(compressor, "_compression_cancelled_check", None)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not (callable(cancelled) and cancelled()):
                time.sleep(0.0005)
            raise AuxiliaryExplicitCancellation()
        return [{"role": "user", "content": "summary of earlier turns"}, original[-1]]

    compressor.compress = fake_compress
    real_route = cc.resolve_compression_fallback_route

    def route_after_primary_unwound():
        # Pin the race outcome from the report: the primary persisted its backoff before the retry ran.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and compressor._summary_failure_cooldown_until <= time.monotonic():
            time.sleep(0.001)
        return real_route()

    monkeypatch.setattr(cc, "resolve_context_compression_timeouts", lambda compression_cfg=None: (0.4, 4.0))
    monkeypatch.setattr(cc, "resolve_compression_fallback_route", route_after_primary_unwound)
    with _patch_chain([CHAIN_ENTRY]):
        out_msgs, _prompt = agent._compress_context(live, "sys", approx_tokens=50_000)

    assert [r[0] for r in routes] == [None, "fallback_chain[0](custom)"]
    assert routes[1][1] is True, "the same-turn retry must bypass the cooldown the primary just armed"
    assert len(out_msgs) == 2 and out_msgs is not live
    assert getattr(agent, "_last_compression_timed_out", None) is not True
