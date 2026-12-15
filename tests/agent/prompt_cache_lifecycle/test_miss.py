"""The local prompt-cache miss explanation: observed miss apart from its suspected cause, content-free."""

import json
import time
import uuid
from types import SimpleNamespace

from agent.prompt_cache_clock import PROVEN, CacheEvent, _display_route
from agent.prompt_cache_lifecycle.miss import miss_payload, observe_request, observe_response, render_miss_line
from agent.usage_pricing import normalize_usage

SECRET = "the user's private prompt text"


def _agent(session_id=None):
    return SimpleNamespace(session_id=session_id or uuid.uuid4().hex, provider="anthropic", base_url="https://api.anthropic.com",
                           model="claude-test", context_compressor=SimpleNamespace(compression_count=0),
                           _session_db=None, _delegate_depth=0)


def _request(*, effort="medium", tools=("read_file",), turns=1, thinking=None, cache_key=None):
    messages = [{"role": "system", "content": SECRET}]
    for n in range(turns):
        messages += [{"role": "user", "content": f"{SECRET} {n}"}, {"role": "assistant", "content": "ok"}]
    request = {"model": "claude-test", "tools": [{"name": name} for name in tools], "messages": messages,
               "output_config": {"effort": effort}}
    if thinking:
        request["thinking"] = {"type": thinking}
    if cache_key:
        request["prompt_cache_key"] = cache_key
    return request


def _turn(agent, request, *, read, write, prompt=10_000, upstream=None):
    observe_request(agent, request)
    observe_response(agent, SimpleNamespace(cache_read_tokens=read, cache_write_tokens=write, prompt_tokens=prompt,
                                            cache_reported=True, cache_write_reported=True), upstream=upstream)
    return miss_payload(agent)


def _prove_expired(agent):
    now = time.time()
    agent._prompt_cache_clock = CacheEvent(
        route=_display_route(agent), destination=_display_route(agent), route_class="anthropic_spec",
        requested_ttl="5m", sent_at=now - 400, read_tokens=9_000, write_tokens=0, tier="5m", confidence=PROVEN,
        reason="anthropic_usage_split", coverage={"5m": now - 100}, guaranteed_until=now - 100,
        estimated_until=now - 100, session_id=agent.session_id, generation=None)
    agent._prompt_cache_clock_restored, agent._prompt_cache_compression_mark = True, 0


def test_each_miss_names_the_change_that_caused_it_and_counts_expected_apart():
    agent = _agent()
    assert _turn(agent, _request(), read=0, write=9_000)["observed"] == "first"
    assert _turn(agent, _request(turns=2), read=9_000, write=500)["observed"] == "hit"

    # Only the effort changed: the prompt pieces match, so effort is the likely cause.
    state = _turn(agent, _request(effort="high", turns=3), read=0, write=10_000)
    assert (state["observed"], state["last"]["cause"], state["last"]["confidence"]) == ("miss", "effort_changed", "likely")
    # Only the tool list changed: the first changed piece is the tools.
    state = _turn(agent, _request(effort="high", tools=("read_file", "web_search"), turns=4), read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["diverged_at"]) == ("tools_changed", "tools")

    # Only the thinking mode changed.
    base = dict(effort="high", tools=("read_file", "web_search"))
    state = _turn(agent, _request(**base, thinking="adaptive", turns=5), read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("thinking_changed", "likely")
    base["thinking"] = "adaptive"
    # Only the cache scope changed: the same agent now asks under another cache key.
    state = _turn(agent, _request(**base, cache_key="k2", turns=6), read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["diverged_at"]) == ("scope_changed", "none")
    base["cache_key"] = "k2"
    # Only the upstream that served the reply changed.
    _turn(agent, _request(**base, turns=7), read=10_000, write=0, upstream="Anthropic")
    state = _turn(agent, _request(**base, turns=8), read=0, write=10_000, upstream="Google")
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("upstream_changed", "likely")

    # An identical request read cold, with no clock proof: nothing changed on Hermes' side, cause unknown;
    # never blamed on expiry.
    same = _request(**base, turns=9)
    _turn(agent, same, read=10_000, write=0, upstream="Google")
    state = _turn(agent, same, read=0, write=10_000, upstream="Google")
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("unexplained", "unknown")
    # The same cold read after the clock proved the entry ended: expiry, as a possibility.
    _turn(agent, same, read=10_000, write=0)
    _prove_expired(agent)
    state = _turn(agent, same, read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("expired", "possible")
    assert (state["surprises"], state["expected"]) == (7, 0)
    # The provider-reported writes are kept apart from Hermes' estimate of what was not read.
    _turn(agent, same, read=10_000, write=0)
    state = _turn(agent, same, read=1_000, write=8_000)
    assert (state["written_tokens"], state["recached_tokens"]) == (78_000, 79_000)

    # A controlled compaction is expected and counted apart from the surprises, even though the session's
    # agent was rebuilt for it: the rebuilt agent picks up the conversation's ledger.
    agent._prompt_cache_clock = None
    _turn(agent, same, read=10_000, write=0)
    agent = _agent(agent.session_id)
    agent.context_compressor.compression_count = 1
    state = _turn(agent, _request(turns=1), read=0, write=4_000, prompt=4_000)
    assert (state["last"]["kind"], state["last"]["cause"], state["expected"], state["surprises"]) == (
        "expected", "compaction", 1, 8)

    # A later hit moves the observation on and keeps the last miss as it was.
    last = state["last"]
    state = _turn(agent, _request(turns=2), read=4_000, write=300, prompt=4_300)
    assert state["observed"] == "hit" and state["last"] == last


def test_unreported_cache_is_unknown_explicit_zero_is_a_miss_and_nothing_stored_carries_the_prompt():
    agent = _agent()
    reply = lambda usage: observe_response(agent, normalize_usage(usage, provider="openrouter"))
    observe_request(agent, _request())
    reply({"prompt_tokens": 9_000, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 9_000}})
    # No cache counter on the wire: a hit cannot be told from a miss, so nothing is counted.
    observe_request(agent, _request(turns=2))
    reply({"prompt_tokens": 9_500})
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"], state["expected"]) == ("unreported", 0, 0)
    assert "unknown" in (render_miss_line(state) or "")
    # An explicit zero read is a reported cold read: a miss.
    observe_request(agent, _request(turns=3))
    reply({"prompt_tokens": 9_900, "prompt_tokens_details": {"cached_tokens": 0}})
    assert miss_payload(agent)["observed"] == "miss"
    assert SECRET not in json.dumps(miss_payload(agent)) and SECRET not in repr(agent._prompt_cache_miss_ledger)
    # A warm read, then a reply naming only a write counter: no read was observed, so no miss is counted.
    observe_request(agent, _request(turns=4))
    reply({"prompt_tokens": 9_900, "prompt_tokens_details": {"cached_tokens": 9_000}})
    observe_request(agent, _request(turns=5))
    reply({"prompt_tokens": 10_000, "prompt_tokens_details": {"cache_write_tokens": 500}})
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"]) == ("unreported", 1)
    # A cold read naming no write counter (this one and the one above): the write is unknown, never a
    # reported zero.
    observe_request(agent, _request(turns=6))
    reply({"prompt_tokens": 10_100, "prompt_tokens_details": {"cached_tokens": 0}})
    state = miss_payload(agent)
    assert (state["observed"], state["last"]["write_tokens"], state["writes_unknown"]) == ("miss", None, 2)

    # A subagent keeps its own ledger and its misses reach the root chat's tally.
    child = _agent()
    child._delegate_depth, child._delegate_parent_ref = 1, (lambda: agent)
    assert _turn(child, _request(), read=0, write=9_000)["scope"] == "child"
    _turn(child, _request(turns=2), read=0, write=9_500)
    children = miss_payload(agent)["children"]
    assert (children["surprises"], children["written_tokens"], miss_payload(agent)["scope"]) == (1, 9_500, "main")


def test_a_rebuilt_agent_keeps_its_profiles_history_and_another_profile_never_sees_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "alpha"))
    agent = _agent()
    _turn(agent, _request(), read=0, write=9_000)
    _turn(agent, _request(effort="high", turns=2), read=0, write=9_500)
    assert miss_payload(_agent(agent.session_id))["surprises"] == 1  # same profile, rebuilt agent
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "beta"))
    assert miss_payload(_agent(agent.session_id)) is None  # same session id, other profile


def test_reads_without_write_counters_keep_counting_each_cold_reply_and_show_writes_as_unknown():
    """A route reporting reads but never writes: every cold read after a warm one is its own miss, and
    ``/context`` never claims a reported zero write for them."""
    agent = _agent()
    reply = lambda cached: observe_response(agent, normalize_usage(
        {"prompt_tokens": 10_000, "prompt_tokens_details": {"cached_tokens": cached}}, provider="openrouter"))
    for turn, cached in enumerate((9_000, 9_000, 0, 0, 0), start=1):
        observe_request(agent, _request(turns=turn))
        reply(cached)
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"], state["writes_unknown"]) == ("miss", 3, 3)
    line = render_miss_line(state)
    assert "3 of them did not report writes" in line, line


def test_after_compaction_a_fully_cached_shorter_prompt_is_a_hit_and_repeated_cold_reads_stay_misses():
    """Reads reported, writes not: compaction shrinks a 40,000-token prompt to 8,000. A reply reading all
    8,000 is a hit; repeated cold reads stay misses. Only a reported prompt total proves the shrink: an
    Anthropic-shape reply without its write counter (input excludes writes) or no total at all proves nothing."""
    def run(reads, usage):
        agent = _agent()
        for turn, cached in enumerate(reads):
            agent.context_compressor.compression_count = int(turn > 0)
            observe_request(agent, _request(turns=turn + 1))
            observe_response(agent, normalize_usage(usage(40_000 if turn == 0 else 8_000, cached), **route))
        state = miss_payload(agent) or {}
        return state["observed"], state["expected"], state["surprises"]

    route = {"provider": "openrouter"}
    chat = lambda total, cached: {"prompt_tokens": total, "prompt_tokens_details": {"cached_tokens": cached}}
    assert run((40_000, 8_000, 8_000, 8_000), chat) == ("hit", 0, 0)
    assert run((40_000, 0, 0, 0), chat) == ("miss", 1, 2)
    no_total = lambda total, cached: {"prompt_tokens_details": {"cached_tokens": cached}}
    assert run((40_000, 8_000, 8_000, 8_000), no_total)[0] == "miss"  # absent total is not a zero-size prompt
    route = {"provider": "anthropic", "api_mode": "anthropic_messages"}
    no_write = lambda total, cached: {"input_tokens": total - cached, "cache_read_input_tokens": cached}
    assert run((40_000, 8_000, 8_000, 8_000), no_write)[0] == "miss"  # writes may hide outside input_tokens


def test_a_background_review_fork_never_moves_its_chats_baseline_or_in_flight_request():
    """The review fork shares the chat's session id; its own requests and replies stay out of the chat's
    ledger, so a reply is always judged against the request that produced it."""
    chat = _agent()
    _turn(chat, _request(), read=0, write=9_000)
    fork = _agent(chat.session_id)
    fork._persist_disabled, fork._memory_write_origin = True, "background_review"
    observe_request(chat, _request(turns=2))  # the chat's request is in flight ...
    _turn(fork, _request(effort="low", turns=9), read=0, write=0)  # ... while the review runs cold
    observe_response(chat, SimpleNamespace(cache_read_tokens=9_000, cache_write_tokens=500, prompt_tokens=9_500,
                                           cache_reported=True, cache_write_reported=True))
    state = miss_payload(chat)
    assert (state["observed"], state["requests"], state["surprises"]) == ("hit", 2, 0)
    assert miss_payload(_agent(chat.session_id))["requests"] == 2  # a rebuilt chat agent sees only its own
