"""The local prompt-cache miss explanation: observed miss apart from its suspected cause, content-free."""

import json
import time
from types import SimpleNamespace

from agent.prompt_cache_clock import PROVEN, CacheEvent, _display_route
from agent.prompt_cache_lifecycle.miss import miss_payload, observe_request, observe_response, render_miss_line

SECRET = "the user's private prompt text"


def _agent():
    return SimpleNamespace(session_id="s1", provider="anthropic", base_url="https://api.anthropic.com",
                           model="claude-test", context_compressor=SimpleNamespace(compression_count=0),
                           _session_db=None, _delegate_depth=0)


def _request(*, effort="medium", tools=("read_file",), turns=1):
    messages = [{"role": "system", "content": SECRET}]
    for n in range(turns):
        messages += [{"role": "user", "content": f"{SECRET} {n}"}, {"role": "assistant", "content": "ok"}]
    return {"model": "claude-test", "tools": [{"name": name} for name in tools], "messages": messages,
            "output_config": {"effort": effort}}


def _turn(agent, request, *, read, write, prompt=10_000):
    observe_request(agent, request)
    observe_response(agent, SimpleNamespace(cache_read_tokens=read, cache_write_tokens=write, prompt_tokens=prompt))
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

    # An identical request read cold, with no clock proof: the provider dropped it, cause unknown; never expiry.
    same = _request(effort="high", tools=("read_file", "web_search"), turns=5)
    _turn(agent, same, read=10_000, write=0)
    state = _turn(agent, same, read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("provider", "unknown")
    # The same cold read after the clock proved the entry ended: expiry, as a possibility.
    _turn(agent, same, read=10_000, write=0)
    _prove_expired(agent)
    state = _turn(agent, same, read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("expired", "possible")
    assert (state["surprises"], state["expected"]) == (4, 0)
    assert state["recached_tokens"] == 40_000

    # A controlled compaction is expected and counted apart from the surprises.
    agent._prompt_cache_clock = None
    _turn(agent, same, read=10_000, write=0)
    agent.context_compressor.compression_count = 1
    state = _turn(agent, _request(turns=1), read=0, write=4_000, prompt=4_000)
    assert (state["last"]["kind"], state["last"]["cause"], state["expected"], state["surprises"]) == (
        "expected", "compaction", 1, 4)

    # A later hit moves the observation on and keeps the last miss as it was.
    last = state["last"]
    state = _turn(agent, _request(turns=2), read=4_000, write=300, prompt=4_300)
    assert state["observed"] == "hit" and state["last"] == last


def test_unreported_cache_is_unknown_and_nothing_stored_carries_the_prompt():
    agent = _agent()
    _turn(agent, _request(), read=0, write=9_000)
    state = _turn(agent, _request(turns=2), read=0, write=0)
    assert (state["observed"], state["surprises"], state["expected"]) == ("unreported", 0, 0)
    assert "unknown" in (render_miss_line(state) or "")
    _turn(agent, _request(turns=3), read=0, write=9_000)
    assert SECRET not in json.dumps(miss_payload(agent)) and SECRET not in repr(agent._prompt_cache_miss_ledger)
    child = _agent()
    child._delegate_depth = 1
    assert _turn(child, _request(), read=0, write=9_000)["scope"] == "child"
