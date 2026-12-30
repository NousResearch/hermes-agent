"""OpenRouter refuses (404) replayed encrypted reasoning once routing reaches another endpoint than its maker."""
import copy
import logging
from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_anthropic_preserved_thinking_replay import OPENROUTER, _agent, _session_db

REFUSAL = (
    "Your request contains encrypted reasoning or compaction content that was produced under a different model. "
    "Encrypted payloads can only be replayed to the endpoint that created them. Send this conversation to the "
    "original model, or start a new conversation without the encrypted items."
)


def _classify(message):
    error = Exception(f"Error code: 404 - {message}")
    error.status_code = 404
    error.body = {"message": message, "code": 404, "metadata": {"pinned_endpoint_slug": "openai/a|azure"}}
    return classify_api_error(error, provider="openrouter", model="openai/b", base_url=OPENROUTER[1])


@pytest.mark.parametrize(("message", "reason"), [
    (REFUSAL, FailoverReason.thinking_signature),
    ("No endpoints found for openai/b.", FailoverReason.unknown),
    ("model not found", FailoverReason.model_not_found),
])
def test_only_the_encrypted_replay_refusal_is_a_replay_repair(message, reason):
    assert _classify(message).reason is reason


def _turn(sealed):
    details = [{"type": "reasoning.summary", "summary": "s"}, {"type": "reasoning.encrypted", "data": sealed}]
    return [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_details": details}]


def test_a_refused_entry_stays_off_later_requests_while_newer_ones_replay(tmp_path):
    from agent.turn_recovery import _recover_format_errors
    from agent.turn_request_assembly import assemble_api_request
    from agent.turn_retry_state import TurnRetryState

    db = _session_db(tmp_path, "s1")

    def process():
        agent = _agent(db, model="openai/b", route=OPENROUTER)
        agent.api_mode = "chat_completions"
        return agent

    def sealed_on_wire(agent, history):
        request = assemble_api_request(
            agent, messages=copy.deepcopy(history), current_turn_user_idx=len(history) - 1, _ext_prefetch_cache="",
            _plugin_user_context="", active_system_prompt="", pending_moa_prepared_request=None,
            request_logger=logging.getLogger(__name__),
        ).api_messages
        return [d["data"] for m in request for d in m.get("reasoning_details", ()) if "data" in d]

    old, ask = _turn("sealed-by-a"), [{"role": "user", "content": "next"}]
    assert sealed_on_wire(process(), old + ask) == ["sealed-by-a"]
    retry_copy = copy.deepcopy(old + ask)
    assert _recover_format_errors(
        process(), RuntimeError(REFUSAL), SimpleNamespace(reason=_classify(REFUSAL).reason), TurnRetryState(),
        old + ask, retry_copy,
    )
    assert not any("reasoning_details" in message for message in retry_copy)
    assert sealed_on_wire(process(), old + _turn("sealed-by-b") + ask) == ["sealed-by-b"]


def test_a_fork_replays_the_parents_prefix_and_keeps_its_own_refusals_to_itself():
    from agent.anthropic_thinking_replay import apply_rejected_thinking_suppression, drop_rejected_details
    from agent.background_review import build_cache_parity_fork
    from run_agent import AIAgent

    parent = AIAgent(model="openai/b", provider=OPENROUTER[0], base_url=OPENROUTER[1], api_key="test-key",
                     quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
    fork = None

    def replay(agent):
        messages = _turn("sealed-by-a") + _turn("sealed-by-b")
        apply_rejected_thinking_suppression(agent, messages)
        return messages

    try:
        drop_rejected_details(parent, _turn("sealed-by-a"))
        expected = replay(parent)
        assert ["reasoning_details" in m for m in expected if m["role"] == "assistant"] == [False, True]
        fork, _runtime, routed = build_cache_parity_fork(parent, {}, max_iterations=1, write_origin="side_question")
        assert not routed
        assert replay(fork) == expected
        drop_rejected_details(fork, _turn("sealed-by-b"))
        assert replay(parent) == expected
    finally:
        for agent in (fork, parent):
            if agent is not None:
                agent.release_clients()


def test_copilot_opaque_carriers_are_fingerprinted_and_suppressed_durably(tmp_path, monkeypatch):
    from agent.anthropic_thinking_replay import (
        apply_rejected_thinking_suppression,
        drop_rejected_details,
        thinking_retired_by_compaction,
    )
    from agent.reasoning_carriers import CARRIER_TYPE

    monkeypatch.setattr(
        "agent.reasoning_carriers.declared_carrier_keys",
        lambda: (("reasoning_opaque",), ("reasoning_text",)),
    )

    db = _session_db(tmp_path, "s1")

    def process():
        agent = _agent(db, model="claude-sonnet-5.6", route=("copilot", "https://api.business.githubcopilot.com"))
        agent.api_mode = "chat_completions"
        return agent

    def copilot_turn(opaque: str, *, persisted_only: bool = False):
        msg = {
            "role": "assistant",
            "content": "A",
            "reasoning_details": [{"type": CARRIER_TYPE, "reasoning_opaque": opaque, "reasoning_text": "t"}],
        }
        if not persisted_only:
            msg["reasoning_opaque"] = opaque
            msg["reasoning_text"] = "t"
        return [{"role": "user", "content": "Q"}, msg]

    old_live = copilot_turn("sig-old")
    retry_copy = copy.deepcopy(old_live)
    assert drop_rejected_details(process(), retry_copy) == 1
    assert "reasoning_opaque" not in retry_copy[1]
    assert "reasoning_text" not in retry_copy[1]
    assert "reasoning_details" not in retry_copy[1]

    # On a later request (live or resumed with persisted-only carrier record), old is suppressed while new replays.
    rebuilt = copilot_turn("sig-old", persisted_only=True) + copilot_turn("sig-new")
    assert apply_rejected_thinking_suppression(process(), rebuilt) == 1
    assert "reasoning_details" not in rebuilt[1]
    assert rebuilt[3]["reasoning_opaque"] == "sig-new"

    # Compaction retires sealed chat carriers too.
    assert thinking_retired_by_compaction(copilot_turn("sig-compacted", persisted_only=True))
