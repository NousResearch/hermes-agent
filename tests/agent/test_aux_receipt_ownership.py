"""Which session's "where it ran" receipt an auxiliary attempt lands on, and that it lands once."""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

import pytest

from agent.auxiliary_hooks import run_with_aux_hooks
from agent.where_ran import Place, Verdict, receipt

_CLOUD = SimpleNamespace(base_url="https://api.cloud-provider.example/v1")


def _response(text: str = "## Goal\nsummary body") -> SimpleNamespace:
    return SimpleNamespace(model="m", usage=None,
                           choices=[SimpleNamespace(message=SimpleNamespace(content=text, role="assistant"),
                                                    finish_reason="stop")])


def _relay(aux_task: str, client=_CLOUD):
    """The relay funnel every auxiliary attempt goes through, with the provider answered in-process."""
    return run_with_aux_hooks(lambda: _response(), aux_task=aux_task, metadata={}, client=client, kwargs={},
                              provider="p", model="cloud-model", api_mode="chat_completions")


@pytest.mark.parametrize("bound_on", ["compressor", "caller"])
def test_out_of_turn_compression_summary_lands_on_its_session(monkeypatch, bound_on):
    """Manual /compress runs between turns: its cloud summary call must still make the session read cloud,
    whether the compressor knows its session (agent paths) or only the caller does (gateway one-off engine)."""
    import agent.context_compressor as cc

    sid = f"compress-{uuid.uuid4().hex}"
    monkeypatch.setattr(cc, "call_llm", lambda **kw: _relay(kw["task"]))
    compressor = cc.ContextCompressor("main-model", quiet_mode=True)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    if bound_on == "compressor":
        compressor.bind_session_state(None, sid)
        compressor._call_summary_llm(messages, time.monotonic())
    else:
        from agent.auxiliary_hooks import receipt_session

        with receipt_session(sid):
            compressor._call_summary_llm(messages, time.monotonic())

    rec = receipt(sid)
    assert [(s.kind, s.task, s.place, s.calls) for s in rec.steps] == [("auxiliary", "compression", Place.CLOUD, 1)]
    assert rec.verdict is Verdict.CLOUD


def test_moa_aggregator_attempt_is_not_noted_a_second_time(monkeypatch):
    """The aggregator request is the turn's planner call (noted by the main loop): the auxiliary funnel notes
    only the advisors, so one physical request is one receipt entry."""
    from agent import relay_runtime

    sid = f"moa-{uuid.uuid4().hex}"
    turn = SimpleNamespace(lease=SimpleNamespace(session_id=sid, platform="cli"), task_id="t", turn_id="u")
    monkeypatch.setattr(relay_runtime, "current_turn", lambda: turn)
    _relay("moa_reference")
    _relay("moa_aggregator")
    assert [(s.kind, s.task) for s in receipt(sid).steps] == [("auxiliary", "moa_reference")]
