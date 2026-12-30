"""``_LoopState`` carries the turn's recall-visibility state: the live builder seeds the turn's own, a keyword builder may omit it.

The live loop builds its state from the turn's ``TurnContext`` (``_CTX_FIELDS``), so every request of a turn shares that
turn's ``TurnRecall`` (one memo, one indicator) and the next turn gets a fresh one. Other keyword builders (the SDK
fixture, compaction-guard tests) predate the field: it is the last field and optional, and ``None`` takes the path
both consumers already have for a caller without the turn's state (each request judged afresh, no indicator).
"""

from __future__ import annotations

import inspect
from dataclasses import MISSING, fields
from types import SimpleNamespace
from typing import Any

from agent import conversation_loop as cl
from agent.memory_context import TurnRecall


def _ctx(turn_recall: TurnRecall) -> Any:
    ctx = SimpleNamespace(**{name.lstrip("_"): None for name in cl._CTX_FIELDS}, plugin_block_message="")
    ctx.turn_recall, ctx.messages = turn_recall, [{"role": "user", "content": "hi"}]
    return ctx


def _live_state(monkeypatch, ctx: Any) -> Any:
    """The state ``_run_conversation_turn`` builds for ``ctx`` (stopped right after, as a vetoed turn would be)."""
    seen: list[Any] = []
    monkeypatch.setattr(cl, "build_turn_context", lambda *_a, **_k: ctx)
    monkeypatch.setattr(cl, "begin_fast_mode_turn", lambda *_a, **_k: None)
    monkeypatch.setattr(cl, "held_stream_transforms", lambda: ())
    monkeypatch.setattr("agent.voice_turn_route.begin_voice_turn_route", lambda _agent, _messages, prompt: prompt)
    monkeypatch.setattr(cl, "_turn_without_loop", lambda _agent, state, _msg: seen.append(state) or {"final_response": ""})
    cl._run_conversation_turn(SimpleNamespace(_try_refresh_env_client_credentials=lambda: None), "hi")
    return seen[0]


def test_the_live_builder_seeds_each_turns_own_recall_state(monkeypatch):
    first, second = TurnRecall(), TurnRecall()
    one, two = _live_state(monkeypatch, _ctx(first)), _live_state(monkeypatch, _ctx(second))
    assert one._turn_recall is first and two._turn_recall is second  # explicit, per turn, never shared


def _required() -> dict[str, Any]:
    return {f.name: None for f in fields(cl._LoopState) if f.default is MISSING and f.default_factory is MISSING}


def test_a_keyword_builder_may_omit_it_and_an_explicit_one_is_kept():
    assert "_turn_recall" not in _required()
    recall = TurnRecall()
    omitted, explicit = cl._LoopState(**_required()), cl._LoopState(**_required(), _turn_recall=recall)
    assert omitted._turn_recall is None and explicit._turn_recall is recall
    assert cl._LoopState(**_required())._turn_recall is None  # an omitted field shares nothing across states


def test_it_is_the_last_field_so_no_earlier_slot_moves():
    assert [f.name for f in fields(cl._LoopState)][-1] == "_turn_recall"


def test_both_consumers_take_an_omitted_state():
    from agent.turn_iteration_prep import announce_api_call
    from agent.turn_request_assembly import assemble_api_request

    for consumer in (announce_api_call, assemble_api_request):
        assert inspect.signature(consumer).parameters["_turn_recall"].default is None
