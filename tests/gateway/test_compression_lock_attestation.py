"""Real compression attempts attest wait credit only while an in-place, watermark-fenced lease holds.

Split from ``test_compression_hold_per_attempt.py``: these run a real ``AIAgent`` through
``compress_context`` (no virtual clock) and check which lock holders the hold may credit.
"""

from unittest.mock import create_autospec

import pytest

from agent.compaction import compression_lock_attestation as attestation


@pytest.fixture(autouse=True)
def isolated_attestations(monkeypatch):
    """Attestations made by one test never leak into another."""
    monkeypatch.setattr(attestation, "_IN_PLACE_FENCED", {})


def _real_agent(tmp_path, sid, *, in_place):
    import os
    from unittest.mock import patch

    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    db = storage_handle(tmp_path)
    seed_session(db, sid, "cli")
    seed_messages(db, sid, *({"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)))
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=sid, skip_context_files=True,
                        skip_memory=True)
    _configure_attempt(agent, in_place)
    from tests.fixtures.storage_read import conversation

    return db, agent, conversation(db, sid)


def _configure_attempt(agent, in_place):
    agent._compression_feasibility_checked = True
    agent.compression_in_place = in_place
    agent._cached_system_prompt = "sys"
    agent.context_compressor.threshold_tokens = 1_000


def _run_real_attempt(agent, messages, during=lambda: None):
    """Run one real compress_context; returns (holder, attested) read while the summary ran."""
    from agent.conversation_compression import compress_context

    seen = {}

    def summarize(messages, **_kwargs):
        seen["holder"] = agent._active_compression_lock_holder
        seen["attested"] = attestation.is_in_place_fenced(seen["holder"])
        during()
        return [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *messages[-2:]]

    agent.context_compressor.compress = summarize
    compress_context(agent, messages, "sys", approx_tokens=500_000)
    return seen["holder"], seen["attested"]


@pytest.mark.parametrize("flip", [False, True])
def test_real_in_place_attempt_attests_until_release(tmp_path, flip):
    """The attempt's own mode decides, not the current setting: flipping it mid-attempt changes nothing."""
    db, agent, messages = _real_agent(tmp_path, "sess-in-place", in_place=True)
    flip_setting = (lambda: setattr(agent, "compression_in_place", False)) if flip else (lambda: None)
    holder, attested = _run_real_attempt(agent, messages, flip_setting)
    assert holder and attested
    assert agent._last_compaction_in_place is True and agent.session_id == "sess-in-place"
    assert not attestation.is_in_place_fenced(holder)  # withdrawn with the lock
    assert db.coordination.get_compression_lock_holder(session_id="sess-in-place") is None


@pytest.mark.parametrize("flip", [False, True])
def test_real_rotating_attempt_never_attests(tmp_path, flip):
    _db, agent, messages = _real_agent(tmp_path, "sess-rotate", in_place=False)
    flip_setting = (lambda: setattr(agent, "compression_in_place", True)) if flip else (lambda: None)
    holder, attested = _run_real_attempt(agent, messages, flip_setting)
    assert holder and not attested
    assert agent.session_id != "sess-rotate"  # it really rotated
    assert not attestation.is_in_place_fenced(holder)


def test_real_in_place_attempt_without_watermark_never_attests(tmp_path, monkeypatch):
    """A failed watermark capture means the in-place commit archives every row: no credit."""
    from agent import conversation_compression

    def no_watermark(*_a, **_kw):
        raise RuntimeError("watermark read failed")

    monkeypatch.setattr(conversation_compression, "_active_watermark", no_watermark)
    _db, agent, messages = _real_agent(tmp_path, "sess-no-watermark", in_place=True)
    holder, attested = _run_real_attempt(agent, messages)
    assert holder and not attested


def test_release_before_attestation_leaves_none(tmp_path):
    """A lease released before attestation (cancel won lock setup) leaves no attestation behind."""
    from agent.context_engine.host import CompactionLifecycle
    from agent.conversation_compression import _CompressionLease

    lease = _CompressionLease(object(), db=None, sid="s", ttl=1.0, refresh_interval=None, commit_fence=None,
                              lifecycle=create_autospec(CompactionLifecycle, instance=True))
    lease.holder, lease.watermark = "released-holder", 7
    lease.release_holder_only()
    lease.attest_in_place_fenced()
    assert not attestation.is_in_place_fenced("released-holder")
