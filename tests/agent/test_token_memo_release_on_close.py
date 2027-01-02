"""A closed agent's message bodies leave the token-estimate memo.

``_MSG_TOKENS_CACHE`` pins every string it fingerprints, so after ``AIAgent.close()`` a long-lived
``hermes serve`` kept each closed session's message bodies resident until 4096 newer messages evicted
them (~50 MB after 20 sessions x 10 turns of 256 KB replies on macOS).
"""

import threading

from agent.model_metadata import _MSG_TOKENS_CACHE, estimate_messages_tokens_rough
from run_agent import AIAgent
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _pinned_ids() -> set[int]:
    from agent.model_metadata_token_memo import _IDENTITY_CACHE

    return ({id(pin) for pins, _text, _images in _MSG_TOKENS_CACHE.values() for pin in pins}
            | {id(value) for entry in _IDENTITY_CACHE.values() for value in entry[1]
               if type(value) is str})


def _closing_agent(messages: list) -> AIAgent:
    agent = AIAgent.__new__(AIAgent)
    agent.session_id = "memo-release"
    agent.client = None
    agent._active_children_lock = threading.Lock()
    agent._active_children = set()
    agent._end_session_on_close = False
    agent._session_messages = messages
    return agent


def test_close_evicts_the_conversations_memo_entries_and_keeps_others():
    reply = "closed-session reply " * 5000
    other = "another live session's reply " * 5000
    closed = [{"role": "user", "content": "hi there, a long enough opening question for the memo key?"},
              {"role": "assistant", "content": reply}]
    live = [{"role": "assistant", "content": other}]
    before = estimate_messages_tokens_rough(closed)
    estimate_messages_tokens_rough(live)
    assert id(reply) in _pinned_ids() and id(other) in _pinned_ids()

    _closing_agent(closed).close()

    assert id(reply) not in _pinned_ids()
    assert id(other) in _pinned_ids()
    # Eviction only drops a pure-function memo: the estimate is unchanged when recomputed.
    assert estimate_messages_tokens_rough(closed) == before


def test_compression_evicts_the_bodies_the_summary_replaced(tmp_path, monkeypatch):
    """close() only sees the compressed history, so the bodies compression dropped are released then."""
    import os
    from unittest.mock import MagicMock, patch

    from agent.compaction import conversation_compression
    from agent.compaction.conversation_compression import CompressionCommitFence
    from tests.fixtures.storage_seed import seed_session

    db = storage_handle(tmp_path)
    seed_session(db, "S", "cli")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        platform="cli", quiet_mode=True, persistence=db, session_id="S",
                        skip_context_files=True, skip_memory=True)
    agent.context_compressor = MagicMock()
    dropped = "pre-compression tool output " * 5000
    kept = "kept tail reply " * 5000
    history = [{"role": "user", "content": "q" * 80}, {"role": "tool", "content": dropped},
               {"role": "assistant", "content": kept}]
    estimate_messages_tokens_rough(history)
    compressed = [{"role": "user", "content": "[summary] " + "s" * 80}, history[2]]
    monkeypatch.setattr(conversation_compression, "compress_context",
                        lambda *_a, **_kw: (compressed, "prompt"))
    assert id(dropped) in _pinned_ids()

    agent._compress_context(history, "sys", commit_fence=CompressionCommitFence())

    assert id(dropped) not in _pinned_ids()
    assert id(kept) in _pinned_ids()  # still live in the compressed history


def test_close_evicts_the_system_prompt_the_history_never_holds():
    system_prompt = "a long per-session system prompt body " * 2000
    estimate_messages_tokens_rough([{"role": "system", "content": system_prompt}])
    agent = _closing_agent([{"role": "user", "content": "hi"}])
    agent._cached_system_prompt = system_prompt
    assert id(system_prompt) in _pinned_ids()

    agent.close()

    assert id(system_prompt) not in _pinned_ids()


def test_compression_telemetry_does_not_pin_the_one_shot_summary_prompt():
    from agent.compaction.ui.telemetry import CompressionTelemetryMixin

    recorder = CompressionTelemetryMixin()
    recorder._active_compression_telemetry = {"effective_aux_context": None}
    prompt = "summarize this serialized transcript " * 20000

    recorder._record_aux_compression_call(prompt_messages=[{"role": "user", "content": prompt}],
                                          max_tokens=None, duration_ms=1)

    assert recorder._active_compression_telemetry["aux_prompt_tokens"] > 0
    assert id(prompt) not in _pinned_ids()


def test_close_evicts_a_prompt_caching_split_system_prompt():
    from agent.prompt_caching import apply_anthropic_cache_control

    static = "the static, cacheable system prefix " * 2000
    full = static + "\nper-session suffix: today's date and the active model"
    request = apply_anthropic_cache_control([{"role": "system", "content": full}, {"role": "user", "content": "hi"}],
                                            static_system_prefix=static)
    assert isinstance(request[0]["content"], list)  # the real split shape the memo sees
    estimate_messages_tokens_rough(request)
    agent = _closing_agent([{"role": "user", "content": "hi"}])
    agent._cached_system_prompt = full
    agent._cached_system_prompt_static = static
    assert id(static) in _pinned_ids()

    agent.close()

    assert id(static) not in _pinned_ids()


def test_equal_request_only_prompts_share_one_entry_until_their_agent_retires():
    from agent.subagent_lifecycle import bind_subagent_parent

    for retire in (AIAgent.release_clients, AIAgent.close):
        history = [{"role": "user", "content": "restored before the turn " * 100}]
        estimate_messages_tokens_rough(history)
        agent = _closing_agent([{"role": "user", "content": history[0]["content"].encode().decode()}])
        other = _closing_agent([])
        prefix = "system prompt " * 500
        with bind_subagent_parent(other):
            unrelated = prefix + "other"
            estimate_messages_tokens_rough([{"role": "system", "content": unrelated}])
        with bind_subagent_parent(agent):
            estimate_messages_tokens_rough(agent._session_messages)
            copies = [prefix + "ephemeral" for _ in range(5)]
            costs = {estimate_messages_tokens_rough([{"role": "system", "content": s}]) for s in copies}
        assert len(costs) == 1
        ids = set(map(id, copies))
        assert len(ids & _pinned_ids()) == 1
        retire(agent)
        assert not ids & _pinned_ids()
        assert id(history[0]["content"]) not in _pinned_ids()
        assert id(unrelated) in _pinned_ids()
        other.close()


def test_estimate_tracks_new_provider_carrier_declarations(monkeypatch):
    import json

    import providers
    from providers.base import ProviderProfile

    rows = [{"role": "assistant", "content": "ok", "test_memo_blob": "x" * 10000}]
    before = estimate_messages_tokens_rough(rows)
    # Isolate registration in this test's home layer, not the global provider list.
    layer = providers._home_layer()
    monkeypatch.setattr(layer, "registry", dict(layer.registry))
    token = providers._REGISTRATION_TARGET.set(layer)
    try:
        providers.register_provider(ProviderProfile(name="memo-test", base_url="https://example.invalid",
                                                    message_carrier_opaque="test_memo_blob"))
    finally:
        providers._REGISTRATION_TARGET.reset(token)
    warm = estimate_messages_tokens_rough(json.loads(json.dumps(rows)))
    _MSG_TOKENS_CACHE.clear()
    assert warm == estimate_messages_tokens_rough(rows) < before


def test_in_flight_estimate_does_not_repin_after_agent_retires():
    from agent.model_metadata_token_memo import MemoPins, message_fingerprint, remember_message_tokens
    from agent.subagent_lifecycle import bind_subagent_parent

    _MSG_TOKENS_CACHE.clear()
    agent = _closing_agent([])
    ephemeral = "in-flight prompt " * 100
    pins = MemoPins()
    key = (("home", 1), message_fingerprint({"role": "system", "content": ephemeral}, pins))
    with bind_subagent_parent(agent):
        agent.close()  # retirement lands while the estimate is between lookup and remember
        remember_message_tokens(key, (pins, 42, 0))
    assert id(ephemeral) not in _pinned_ids()


def test_identity_snapshot_is_not_published_after_its_fingerprint_entry_retires():
    """The fingerprint-hit path indexes the identity snapshot after lookup; retirement landing
    between the two must not let the snapshot re-pin the retired strings."""
    from agent.model_metadata_token_memo import (MemoPins, message_fingerprint, remember_identity_tokens,
                                                  remember_message_tokens)
    from agent.subagent_lifecycle import bind_subagent_parent

    _MSG_TOKENS_CACHE.clear()
    agent = _closing_agent([])
    msg = {"role": "system", "content": "retired between lookup and publish " * 100}
    pins = MemoPins()
    key = (("home", 1), message_fingerprint(msg, pins))
    pins.pinned_ids = frozenset(map(id, pins))
    with bind_subagent_parent(agent):
        remember_message_tokens(key, (pins, 42, 0))
        agent.close()  # fingerprint entry retired after the lookup that found it
        remember_identity_tokens(("home", 1), msg, 42, 0, key, pins=pins)
    assert id(msg["content"]) not in _pinned_ids()


def test_compaction_eviction_keeps_live_sibling_owned_entries():
    from agent.model_metadata_token_memo import forget_message_token_memo
    from agent.subagent_lifecycle import bind_subagent_parent

    _MSG_TOKENS_CACHE.clear()
    shared = "shared conversation body " * 50
    sibling = _closing_agent([])
    compacting = _closing_agent([])
    with bind_subagent_parent(sibling):
        estimate_messages_tokens_rough([{"role": "user", "content": shared}])
    with bind_subagent_parent(compacting):
        mine = shared.encode().decode() + " extra"
        estimate_messages_tokens_rough([{"role": "user", "content": mine}])
    # Compaction outside a bound turn (e.g. manual /compress) still evicts compacting's own entries
    # without retiring it, while sparing sibling's owned entries.
    forget_message_token_memo(
        [{"role": "user", "content": shared}, {"role": "user", "content": mine}],
        owner=compacting, retire=False,
    )
    assert id(shared) in _pinned_ids()
    assert id(mine) not in _pinned_ids()
    with bind_subagent_parent(compacting):
        fresh = "after non-retiring compaction " * 40
        estimate_messages_tokens_rough([{"role": "user", "content": fresh}])
    assert id(fresh) in _pinned_ids()
    sibling.close()
    compacting.close()
