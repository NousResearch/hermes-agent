"""The live/cold indicator on Hermes' managed llama-server follows the model's idle wait.

The server unloads a model that sat idle, and the prompt cache goes with it. The model's idle wait
restarts with every request, so:

- every finished reply renews the window, a reply that reported no cached tokens included (the first
  of a session, or one that landed in another slot);
- a request that is out counts the unload from its send, and the chat's owner is told at that send;
- a user's own local server and a hosted route keep their rules.
"""

from types import SimpleNamespace

import pytest

import agent.prompt_cache_clock as clock
import agent.prompt_cache_lifecycle as pcl
from agent.usage_pricing import CanonicalUsage
from hermes_cli.local_runtime import growth
from tests.agent.prompt_cache_lifecycle.test_backtest_rulings import _chat
from tests.agent.prompt_cache_lifecycle.test_backtest_rulings import _setup as _backtest_setup

_setup = _backtest_setup  # the autouse fixture: pricing, inert timers, a scratch home

_MANAGED = "http://127.0.0.1:18434/v1"
_OWN = "http://127.0.0.1:11434/v1"
_T0 = 1_000_000.0
_REQUEST = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def now(monkeypatch):
    """The wall clock the code under test reads, and the one managed endpoint."""
    at = [_T0]
    monkeypatch.setattr(clock.time, "time", lambda: at[0])
    monkeypatch.setattr(growth, "is_managed_endpoint", lambda base_url: base_url == _MANAGED)
    return at


def _local(base_url=_MANAGED, **over):
    return _chat(provider="custom", base_url=base_url, model="qwen4-35b-a3b", api_mode="chat_completions",
                 _prompt_cache_clock_restored=True, **over)


def _reply(agent, now, *, sent, finished, cached):
    """One loop request sent at ``sent`` whose reply completes at ``finished``."""
    now[0] = sent
    clock.record_attempt_sent(agent, _REQUEST)
    now[0] = finished
    return clock.record_cache_response(
        agent, CanonicalUsage(input_tokens=70_000 - cached, cache_read_tokens=cached), model=agent.model,
        provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode)


def test_a_reply_with_no_cached_tokens_renews_the_managed_models_window(now):
    """The reply landed in an empty slot and read everything again: the model still went idle when it
    finished, three minutes after the reply before it."""
    agent = _local()
    _reply(agent, now, sent=_T0, finished=_T0, cached=69_000)
    first = clock.prompt_cache_warm_until(agent)
    _reply(agent, now, sent=_T0 + 60, finished=_T0 + 180, cached=0)
    assert clock.prompt_cache_warm_until(agent) == pytest.approx(first + 180)
    assert clock.cache_certainly_warm(clock.cache_window(agent), now=first + 120)


def test_a_reply_with_no_cached_tokens_is_weighed_once_by_the_route_store(now, monkeypatch):
    """The miss a renewed window follows is one sample of how long the route keeps a prefix, not two."""
    import agent.prompt_cache_routes as routes

    seen = []
    monkeypatch.setattr(routes, "observe", lambda **kw: seen.append((kw["read"], kw["write"])))
    agent = _local()
    _reply(agent, now, sent=_T0, finished=_T0, cached=69_000)
    _reply(agent, now, sent=_T0 + 60, finished=_T0 + 180, cached=0)
    assert seen == [(69_000, 0), (0, 0)]


def test_the_first_reply_of_a_session_opens_the_managed_models_window(now):
    agent = _local()
    assert clock.prompt_cache_warm_until(agent) is None
    _reply(agent, now, sent=_T0, finished=_T0 + 120, cached=0)
    warm_until = clock.prompt_cache_warm_until(agent)
    assert warm_until is not None and warm_until > _T0 + 120
    window = clock.cache_window(agent)
    assert clock.cache_certainly_warm(window, now=_T0 + 180) and clock.cache_certainly_cold(window, now=warm_until)


def test_a_reply_with_no_cached_tokens_leaves_other_routes_as_they_were(now):
    """A user's own local server has no unload to count, and a hosted cache that read nothing was not renewed."""
    own = _local(_OWN)
    assert _reply(own, now, sent=_T0, finished=_T0 + 120, cached=0) is None
    assert clock.cache_window(own) is None
    hosted = _chat(provider="openrouter", base_url="https://openrouter.ai/api/v1", model="openai/gpt-5.6",
                   api_mode="chat_completions", _prompt_cache_clock_restored=True)
    _reply(hosted, now, sent=_T0, finished=_T0, cached=69_000)
    before = clock.cache_window(hosted)
    assert _reply(hosted, now, sent=_T0 + 60, finished=_T0 + 180, cached=0) is None
    assert clock.cache_window(hosted) == before


def test_a_request_out_on_the_managed_server_counts_the_unload_from_its_send(now):
    """Ten idle minutes, then a message: the model is busy from that send, so the indicator starts over
    there, and again when the reply finishes two minutes later."""
    agent = _local()
    _reply(agent, now, sent=_T0, finished=_T0, cached=69_000)
    first = clock.prompt_cache_warm_until(agent)
    now[0] = _T0 + 600
    clock.record_attempt_sent(agent, _REQUEST)
    assert clock.prompt_cache_warm_until(agent) == pytest.approx(first + 600)
    now[0] = _T0 + 720
    clock.record_cache_response(agent, CanonicalUsage(input_tokens=500, cache_read_tokens=69_500), model=agent.model,
                                provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode)
    assert clock.prompt_cache_warm_until(agent) == pytest.approx(first + 720)
    assert clock.request_out_end(agent) is None  # folded: the event counts from the reply's completion


def test_a_request_out_moves_no_other_routes_indicator(now):
    own = _local(_OWN)
    _reply(own, now, sent=_T0, finished=_T0, cached=69_000)
    hosted = _chat(_prompt_cache_clock_restored=True)  # Anthropic, 1h markers
    now[0] = _T0
    hosted._prompt_cache_attempt = {"sent_at": _T0, "marker_ttl": "1h"}
    clock.record_cache_response(hosted, CanonicalUsage(input_tokens=3, cache_read_tokens=50_000), model=hosted.model,
                                provider=hosted.provider, base_url=hosted.base_url, api_mode=hosted.api_mode)
    before = clock.prompt_cache_warm_until(hosted)
    now[0] = _T0 + 600
    for agent in (own, hosted):
        agent._prompt_cache_attempt = dict(agent._prompt_cache_attempt, sent_at=_T0 + 600)
    assert clock.prompt_cache_warm_until(own) is None
    assert clock.prompt_cache_warm_until(hosted) == before


def test_a_hosted_route_never_asks_the_local_runtime(now, monkeypatch):
    """Whether a server is Hermes' managed one is read from the runtime's state file and process list.
    A hosted route never asks, whatever the answer would be."""
    asked = []
    monkeypatch.setattr(growth, "is_managed_endpoint", lambda base_url: asked.append(base_url) or True)
    hosted = _chat(provider="openrouter", base_url="https://openrouter.ai/api/v1", model="openai/gpt-5.6",
                   api_mode="chat_completions", _prompt_cache_clock_restored=True)
    _reply(hosted, now, sent=_T0, finished=_T0, cached=69_000)
    before = clock.cache_window(hosted)
    assert _reply(hosted, now, sent=_T0 + 60, finished=_T0 + 180, cached=0) is None
    now[0] = _T0 + 240
    clock.record_attempt_sent(hosted, _REQUEST)
    assert clock.request_out_end(hosted) is None and clock.cache_window(hosted) == before
    assert asked == []


def test_a_provider_that_declares_its_cache_spec_is_on_that_clock_at_the_managed_address(now, monkeypatch):
    """A declared spec governs the route wherever its URL points: a reply that read nothing opens no window."""
    monkeypatch.setattr(clock, "declared_cache_spec", lambda provider, base_url="": "anthropic_spec")
    declared = _local()
    assert _reply(declared, now, sent=_T0, finished=_T0 + 60, cached=0) is None
    assert clock.cache_window(declared) is None


def test_the_chats_owner_hears_of_a_request_going_out_on_the_managed_server(now):
    """Nothing else publishes between a send and its reply: the owner's refresh carries the new end to
    the viewers. A session with no window yet, and a route the send does not move, publish nothing."""
    told = []
    agent = _local(prompt_cache_callback=lambda: told.append(clock.prompt_cache_warm_until(agent)))
    clock.record_attempt_sent(agent, _REQUEST)
    pcl.start_in_flight_prompt_cache_warming(agent, _REQUEST)
    assert told == []  # the first request of the session: no window to move
    _reply(agent, now, sent=_T0, finished=_T0, cached=0)
    first = clock.prompt_cache_warm_until(agent)
    now[0] = _T0 + 600
    clock.record_attempt_sent(agent, _REQUEST)
    pcl.start_in_flight_prompt_cache_warming(agent, _REQUEST)
    assert told == [pytest.approx(first + 600)]

    heard = []
    own = _local(_OWN, prompt_cache_callback=lambda: heard.append(1))
    _reply(own, now, sent=_T0 + 600, finished=_T0 + 600, cached=69_000)
    now[0] = _T0 + 900
    clock.record_attempt_sent(own, _REQUEST)
    pcl.start_in_flight_prompt_cache_warming(own, _REQUEST)
    assert heard == []
