"""Tests for #62452 — compression fallback timeout independence + escalating
timeout cooldown.

Two failure amplifiers when the auxiliary compression route times out:

1. Fallback candidates inherited the primary's exact ``effective_timeout``.
   A fallback tuned differently (or simply slower-but-healthy) died on the
   same clock the primary just burned, guaranteeing chain exhaustion.
   Fix: ``auxiliary.<task>.fallback_chain`` entries may declare their own
   ``timeout``; ``_call_fallback_candidate_sync/async`` resolve it via
   ``_fallback_entry_timeout``.

2. A session whose transcript structurally cannot be summarised within the
   deadline re-attempted every 60s, re-burning the full timeout on every
   subsequent turn. Fix: consecutive timeout-class failures escalate the
   cooldown 60s → 300s → 900s; any successful summary resets the streak.
"""

import asyncio
from types import SimpleNamespace

import pytest

from agent.compaction import context_compressor
from agent.auxiliary_client import _call_fallback_candidate_sync
from agent.compaction.context_compressor import ContextCompressor
from tests.fakes.fake_llm_provider import MODEL_ID, Error


# ---------------------------------------------------------------------------
# _fallback_entry_timeout — label parsing + config resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("local,entry,caller,seconds,marked", [
    (False, None, None, 300, True),  # explicit 300 on a previous hop does not survive
    (False, 300, None, 300, False),
    (False, 210, 45, 45, False),
    (True, None, None, 60, False),
    (True, 90, None, 90, False),
])
def test_fallback_recomputes_compression_budget(mode, local, entry, caller, seconds, marked):
    from agent import auxiliary_client as aux
    from agent.auxiliary_task_config import session_auxiliary_scope
    from hermes_cli.timeouts import FloorTimeout

    url = "http://127.0.0.1:8100/v1" if local else "https://example.invalid/v1"
    chain = [{"provider": "custom", "base_url": url, "timeout": entry}]
    seen = []

    def create(**kwargs):
        seen.append(kwargs["timeout"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    async def acreate(**kwargs):
        return create(**kwargs)

    client = SimpleNamespace(base_url=url, chat=SimpleNamespace(
        completions=SimpleNamespace(create=create if mode == "sync" else acreate)))
    with session_auxiliary_scope({"compression": {"timeout": 60, "fallback_chain": chain}}):
        kwargs = dict(task="compression", messages=[{"role": "user", "content": "hi"}],
                      temperature=None, max_tokens=None, tools=None, effective_extra_body={},
                      effective_timeout=300 if marked else FloorTimeout(300), reasoning_config=None)
        if caller is not None:
            kwargs["timeout_override"] = caller
        args = (client, "tiny", "fallback_chain[0](custom)")
        if mode == "sync":
            aux._call_fallback_candidate_sync(*args, **kwargs)
        else:
            asyncio.run(aux._call_fallback_candidate_async(*args, classify_as="custom", **kwargs))
    assert seen == [seconds]
    assert isinstance(seen[0], FloorTimeout) is marked


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_auto_promoted_fallback_keeps_its_budget_on_cache_hit(hermes_home, monkeypatch, mode):
    from agent import auxiliary_client as aux

    url = "http://127.0.0.1:8000/v1"
    chain = [{"provider": "custom", "base_url": url, "timeout": 90, "model": "tiny"}]
    hermes_home.write_config({"auxiliary": {"compression": {"timeout": 60, "fallback_chain": chain}}})
    seen = []

    def create(**kwargs):
        seen.append(kwargs["timeout"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    async def acreate(**kwargs):
        return create(**kwargs)

    def client(fn):
        return SimpleNamespace(base_url=url, chat=SimpleNamespace(completions=SimpleNamespace(create=fn)))

    sync, converted = client(create), client(acreate)
    selections = []

    def choose(*args, **kw):
        selections.append(True)
        return sync, "tiny", "fallback_chain[0](custom)"

    monkeypatch.setattr(aux, "_client_cache", {})
    monkeypatch.setattr(aux, "_try_main_provider_route", lambda *a, **kw: None)
    monkeypatch.setattr(aux, "_try_configured_fallback_chain", choose)
    monkeypatch.setattr(aux, "_to_async_client", lambda *a, **kw: (converted, "tiny"))
    for caller in (None, 45):
        kwargs = dict(task="compression", provider="auto", messages=[{"role": "user", "content": "hi"}], timeout=caller)
        if mode == "sync":
            aux.call_llm(**kwargs)
        else:
            await aux.async_call_llm(**kwargs)
    assert selections == [True]
    assert aux._effective_provider_for_client(sync if mode == "sync" else converted, "auto") == "custom"
    assert seen == [90, 45]

    # A different route can take over the same fallback index after a reload.
    # Its timeout must not be applied to the old cached client.
    url = "https://other.invalid/v1"
    sync, converted = client(create), client(acreate)
    chain = [{"provider": "custom", "base_url": url, "timeout": 510, "model": "tiny"}]
    hermes_home.write_config({"auxiliary": {"compression": {"timeout": 60, "fallback_chain": chain}}})
    kwargs["timeout"] = None
    if mode == "sync":
        aux.call_llm(**kwargs)
    else:
        await aux.async_call_llm(**kwargs)
    assert seen[-1] == 510
    assert selections == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("new_route, expected", [(1, 500), (0, 60)])
async def test_auto_retry_uses_the_rebuilt_route_budget(hermes_home, monkeypatch, mode, new_route, expected):
    from agent import auxiliary_client as aux

    chain = [{"provider": "custom", "base_url": f"http://127.0.0.1:{port}/v1", "timeout": timeout, "model": "tiny"}
             for port, timeout in ((8000, 60), (8001, 500))]
    hermes_home.write_config({"auxiliary": {"compression": {"timeout": 70, "fallback_chain": chain}}})
    routes = iter([1, new_route])
    seen = []

    def make(url, asynchronous=False):
        def create(**kwargs):
            seen.append((url, kwargs["timeout"]))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        async def acreate(**kwargs):
            return create(**kwargs)

        return SimpleNamespace(base_url=url, chat=SimpleNamespace(
            completions=SimpleNamespace(create=acreate if asynchronous else create)))

    def choose(*args, **kw):
        index = next(routes)
        return make(chain[index]["base_url"]), "tiny", f"fallback_chain[{index}](custom)"

    monkeypatch.setattr(aux, "_client_cache", {})
    monkeypatch.setattr(aux, "_try_main_provider_route", lambda *a, **kw: None)
    monkeypatch.setattr(aux, "_try_configured_fallback_chain", choose)
    monkeypatch.setattr(aux, "_to_async_client", lambda client, *a, **kw: (make(client.base_url, True), "tiny"))
    messages = [{"role": "user", "content": "hi"}]
    if mode == "sync":
        aux.call_llm(task="compression", provider="auto", messages=messages)
    else:
        await aux.async_call_llm(task="compression", provider="auto", messages=messages)
    # Exercise the real credential recovery retry path with a cold client cache.
    aux._client_cache.clear()
    retry = dict(task="compression", resolved_provider="auto", resolved_model=None, resolved_base_url=None,
                 resolved_api_key=None, resolved_api_mode=None, main_runtime=None, final_model="tiny",
                 messages=messages, temperature=None, max_tokens=None, tools=None, effective_timeout=500,
                 effective_extra_body={}, reasoning_config=None)
    if mode == "sync":
        aux._retry_same_provider_sync(**retry)
    else:
        await aux._retry_same_provider_async(**retry)
    assert seen == [(chain[1]["base_url"], 500), (chain[new_route]["base_url"], expected)]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("next_timeout,expected", [(510, 510), (None, 300)])
def test_stall_retry_pin_only_sets_its_own_request_timeout(monkeypatch, async_mode, next_timeout, expected):
    from agent import auxiliary_client as aux
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.compaction.persistence.locks import resolve_compression_fallback_route
    from hermes_cli.timeouts import FloorTimeout

    first = SimpleNamespace(base_url="http://127.0.0.1:8000/v1")
    second = SimpleNamespace(base_url="https://other.invalid/v1")
    chain = [
        {"provider": "custom", "base_url": first.base_url, "timeout": 45, "model": "a"},
        {"provider": "custom", "base_url": second.base_url, "timeout": next_timeout, "model": "b"},
    ]
    monkeypatch.setattr(aux, "_resolve_call_client", lambda *a, **kw: (first, "a", "custom", "custom"))
    with session_auxiliary_scope({"compression": {"timeout": 60, "fallback_chain": chain}}):
        with context_compressor.pin_summary_route(resolve_compression_fallback_route()):
            pinned = context_compressor._pinned_summary_call_kwargs()
        initial, retry, candidate = aux._plan_aux_call(
            task="compression", async_mode=async_mode, main_runtime=None,
            messages=[{"role": "user", "content": "hi"}], temperature=None, max_tokens=None,
            tools=None, extra_body=None, reasoning_config=None, extra_headers=None, route_info=None,
            api_mode=None, api_key=None, **pinned,
        )
        assert initial.effective_timeout == retry["timeout_override"] == 45
        _, request, _ = aux._plan_fallback_candidate(
            second, "b", "fallback_chain[1](custom)", apply_fast_lane=False, **candidate,
        )
    assert request["timeout"] == expected
    assert isinstance(request["timeout"], FloorTimeout) is (next_timeout is None)


@pytest.mark.parametrize("task", ["compression", "title"])
def test_rebuild_respects_the_original_destination_outside_compression(task):
    from agent import auxiliary_client as aux
    from agent.auxiliary_task_config import session_auxiliary_scope

    configured = "https://configured.invalid/v1"
    refreshed = "http://127.0.0.1:8010/v1"
    route = {"provider": "custom", "base_url": configured, "model": "tiny"}
    with session_auxiliary_scope({task: {"timeout": 75, "fallback_chain": [route]}}):
        _, _, rebuild = aux._plan_fallback_candidate(
            SimpleNamespace(base_url=configured), "tiny", "fallback_chain[0](custom)", task=task,
            messages=[{"role": "user", "content": "hi"}], temperature=None, max_tokens=None, tools=None,
            effective_extra_body={}, effective_timeout=300, reasoning_config=None, apply_fast_lane=False,
        )
        dest, kwargs = rebuild("custom", SimpleNamespace(base_url=refreshed), "tiny")
        assert dest.base_url == (refreshed if task == "compression" else configured)
        assert kwargs["timeout"] == (75 if task == "compression" else 300)
        assert rebuild("custom", SimpleNamespace(base_url=refreshed), "tiny", configured)[0].base_url == configured


def test_fallback_candidate_call_uses_entry_timeout(hermes_home):
    """The wire call for a configured-chain candidate carries the entry's own
    timeout, not the task-level one the primary just burned."""
    seen = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    fb_client = SimpleNamespace(
        base_url="https://example.invalid/v1",
        chat=SimpleNamespace(completions=_FakeCompletions()),
    )
    chain = [{"provider": "custom", "timeout": 240}]
    hermes_home.write_config({"auxiliary": {"compression": {"fallback_chain": chain}}})
    resp = _call_fallback_candidate_sync(
        fb_client, "deepseek-v4-flash", "fallback_chain[0](custom)",
        task="compression", messages=[{"role": "user", "content": "hi"}],
        temperature=None, max_tokens=None, tools=None,
        effective_timeout=30.0,  # the primary's burned budget
        effective_extra_body={}, reasoning_config=None,
    )
    assert resp is not None
    assert seen.get("timeout") == 240.0


# ---------------------------------------------------------------------------
# Escalating timeout cooldown — 60s → 300s → 900s, reset on success
# ---------------------------------------------------------------------------


def _make_compressor(fake_llm):
    return ContextCompressor(
        model=MODEL_ID,
        config_context_length=100_000,
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        quiet_mode=True,
    )


def _msgs():
    return [
        {"role": "user", "content": "u1 " + "x" * 200},
        {"role": "assistant", "content": "a1 " + "y" * 200},
        {"role": "user", "content": "u2 " + "z" * 200},
    ]


def test_timeout_streak_resets_on_success(fake_llm, fake_clock):
    fake_clock.install(context_compressor)
    c = _make_compressor(fake_llm)
    fake_llm.set_aux_responder(lambda _req: Error(504, "Request timed out."))

    fake_clock.set_monotonic(1000.0)
    assert c._generate_summary(_msgs()) is None
    fake_clock.set_monotonic(2000.0)
    assert c._generate_summary(_msgs()) is None
    assert c._consecutive_timeout_failures == 2

    # A successful summary clears the cooldown AND the streak.
    c._clear_compression_failure_cooldown()
    assert c._consecutive_timeout_failures == 0

    # The next timeout starts back at the 60s rung.
    fake_clock.set_monotonic(5000.0)
    assert c._generate_summary(_msgs()) is None
    assert c._summary_failure_cooldown_until == 5000.0 + 60


def test_non_timeout_transient_errors_keep_flat_cooldown(fake_llm, fake_clock):
    """Non-timeout transient errors keep the flat 60s cooldown —
    escalation is scoped to timeout-class failures only."""
    fake_clock.install(context_compressor)
    c = _make_compressor(fake_llm)
    fake_llm.set_aux_responder(lambda _req: Error(500, "internal server error"))

    fake_clock.set_monotonic(1000.0)
    assert c._generate_summary(_msgs()) is None
    assert c._summary_failure_cooldown_until == 1000.0 + 60

    # And it does not advance the timeout streak.
    assert getattr(c, "_consecutive_timeout_failures", 0) == 0
