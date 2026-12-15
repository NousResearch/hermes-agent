"""spend-reserve, loaded through real plugin discovery and driven through the real llm_execution and
auxiliary_execution middleware chains: a counting fake provider stands in for the network."""

import asyncio
import contextvars
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "spend-reserve"


@pytest.fixture
def plugin(tmp_path, monkeypatch, request):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # 1 call = 1000 output tokens at $100/M = $0.10 (the prompts below are a few tokens).
    settings = {"prices": {"test-model": {"input": 0.0, "output": 100.0}}, **request.param}
    config = {"plugins": {"enabled": ["spend-reserve"], "entries": {"spend-reserve": {"settings": settings}}}}
    (home / "config.yaml").write_text(json.dumps(config))  # JSON is valid YAML
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    discover_plugins(force=True)
    assert "spend-reserve" in get_plugin_manager()._plugins
    return home


def _module():
    return next(mod for mod in list(sys.modules.values()) if getattr(mod, "PLUGIN_NAME", None) == "spend-reserve")


@pytest.mark.parametrize("plugin", [{"per_task_usd": 0.0}], indirect=True)
def test_incomplete_price_is_not_an_explicit_free_rate(plugin):
    sr = _module()
    zero = {"input": 0, "output": 0}
    for rate in ({}, {"input": 0}, {"output": 0}, None, *(
        {**zero, "output": value} for value in (None, False, -1, "nan", "inf", "bad")
    )):
        settings = {"per_task_usd": 0, "prices": {"x": zero, "vendor/x": rate}}
        policy = sr._ledger.Policy.from_settings(settings)
        assert policy.cost("x", 10, 1000) == 0
        for allow in (False, True):
            policy = sr._ledger.Policy.from_settings({**settings, "allow_unpriced": allow})
            estimate = policy.cost("vendor/x", 10, 1000)
            result = sr.LEDGER.admit(policy=policy, tree="root", job="", model="vendor/x", estimate=estimate)
            assert result.granted is allow
            assert estimate is None


@pytest.mark.parametrize("plugin", [{"per_task_usd": 0.1}], indirect=True)
def test_task_hold_distinguishes_settled_from_pending_on_same_root(plugin):
    sr = _module()
    policy = sr._policy()
    args = dict(policy=policy, job="", model="test-model")
    paid = sr.LEDGER.admit(**args, tree="root", estimate=0.03)
    sr.LEDGER.settle(paid.entry_id, 0.02)
    assert sr.LEDGER.admit(**args, tree="other", estimate=0.01).granted
    assert sr.LEDGER.admit(**args, tree="root", estimate=0.06).granted
    held = sr.LEDGER.admit(**args, tree="root", estimate=0.03)
    assert held.reason == "task"
    assert "spent $0.02 | in flight $0.06" in sr.held_text(held, policy, "test-model")


class Provider:
    """Counts calls that reached it; optionally fails them."""

    def __init__(self, fail=None):
        self.calls, self.fail, self.lock = 0, fail, threading.Lock()

    def __call__(self, request=None):
        with self.lock:
            self.calls += 1
        if self.fail:
            raise self.fail
        return SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=0, completion_tokens=1000))


def _rate_limited():
    """What the OpenAI SDK raises on a bare HTTP 429."""
    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.test/v1/chat/completions"))
    return openai.RateLimitError("Too Many Requests", response=response, body=None)


REQUEST = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1000}


def call(provider, session_id="chat"):
    from hermes_cli.middleware import LocalReply, run_llm_execution_middleware

    response = run_llm_execution_middleware(dict(REQUEST), provider, session_id=session_id, model="test-model")
    return "held" if isinstance(response, LocalReply) else "ran"


@pytest.mark.parametrize("plugin", [{"per_task_usd": 0.5}], indirect=True)
def test_one_run_shares_one_limit_across_racing_subagents_retries_and_stops(plugin):
    from agent.delegation_context import delegated_child_context
    from gateway.session_context import scoped_current_session_id

    provider = Provider()
    with scoped_current_session_id("parent"):
        # Per-run limit $0.50 = 5 calls. The parent spends 4; two subagents race for the last one.
        assert [call(provider, "parent") for _ in range(4)] == ["ran"] * 4
        barrier, outcomes = threading.Barrier(2), []

        def child(name):
            with delegated_child_context(name):
                barrier.wait()
                outcomes.append(call(provider, name))

        # Children run on worker threads that carry the parent's context, as delegate_task's do.
        workers = [threading.Thread(target=contextvars.copy_context().run, args=(child, f"child-{i}"))
                   for i in (1, 2)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        assert sorted(outcomes) == ["held", "ran"] and provider.calls == 5
        # A retry is a new call against the same run: it cannot reset the allowance.
        assert call(provider, "parent") == "held" and provider.calls == 5

    # A stopped call gives its hold back: with $0.10 left in another run, a call that is
    # interrupted releases it, and the next call can still use it.
    with scoped_current_session_id("other"):
        assert [call(provider, "other") for _ in range(4)] == ["ran"] * 4
        with pytest.raises(KeyboardInterrupt):
            call(Provider(fail=KeyboardInterrupt()), "other")
        assert call(provider, "other") == "ran"
        assert call(provider, "other") == "held"


@pytest.mark.parametrize("plugin", [{"daily_usd": 1.0, "reserves": {"brief": 0.4}}], indirect=True)
def test_a_reserved_job_keeps_its_share_while_ad_hoc_work_is_held(plugin):
    from cron.execution_identity import enter_cron_execution, exit_cron_execution
    from gateway.session_context import scoped_current_session_id

    sr = _module()
    provider = Provider()
    # Allowance $1.00 with $0.40 set aside for "brief": ad hoc chats get $0.60 (six calls).
    outcomes = []
    for i in range(8):
        with scoped_current_session_id(f"chat-{i}"):
            outcomes.append(call(provider, f"chat-{i}"))
    assert outcomes == ["ran"] * 6 + ["held"] * 2

    job = {"id": "j1", "name": "brief", "prompt": "x", "deliver": "local"}
    token = enter_cron_execution(job, "exec-1", {"source": "builtin"})
    try:
        # The provider answers HTTP 429 (no quota wording): the job is held by the provider, its
        # reserve stays kept, and the SDK's own error type reaches the caller.
        exhausted = Provider(fail=_rate_limited())
        with pytest.raises(openai.RateLimitError):
            call(exhausted, "cron-session")
        status = sr.render_status(sr.LEDGER.snapshot(sr._policy()), sr._policy())
        assert "brief  reserve $0.40 | used $0.00 | kept $0.40" in status
        assert "provider capacity is not guaranteed" in status
        # Once the provider answers, the brief still gets its whole reserve.
        assert [call(provider, "cron-session") for _ in range(4)] == ["ran"] * 4
    finally:
        exit_cron_execution(token)
    assert provider.calls == 10


_HOLDER = textwrap.dedent("""
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("sr_holder", sys.argv[1] + "/__init__.py",
                                                  submodule_search_locations=[sys.argv[1]])
    sr = importlib.util.module_from_spec(spec); sys.modules["sr_holder"] = sr; spec.loader.exec_module(sr)
    policy = sr._ledger.Policy.from_settings({"daily_usd": 0.12, "reserves": {"brief": 0.06},
                                              "prices": {"test-model": {"input": 0, "output": 100}}})
    decision = sr.LEDGER.admit(policy=policy, tree="session:long-stream", job="", model="test-model", estimate=0.06)
    print("granted" if decision.granted else decision.reason, flush=True)
    sys.stdin.read()  # an in-flight call: never settles until this process is killed
""")


@pytest.mark.platforms("any")  # the owner lock is flock on POSIX and msvcrt on Windows
@pytest.mark.parametrize("plugin", [{"daily_usd": 0.12, "reserves": {"brief": 0.06}}], indirect=True)
def test_a_running_call_keeps_its_booking_until_its_process_dies(plugin):
    """A long call in another process keeps its booking however much time passes; once that
    process dies without settling, its booking comes back."""
    sr = _module()
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, str(PLUGIN_DIR)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(PLUGIN_DIR.parents[1])})
    try:
        assert holder.stdout.readline().strip() == "granted"
        # A day later by this process's clock, with the first call still running.
        later = sr._ledger.Ledger(sr._connect, sr._owners_dir, clock=lambda: __import__("time").time() + 86400)
        policy = sr._ledger.Policy.from_settings({"daily_usd": 0.12, "reserves": {"brief": 0.06}, "hold_ttl_seconds": 0.2,
                                                  "prices": {"test-model": {"input": 0, "output": 100}}})
        ad_hoc = later.admit(policy=policy, tree="session:second", job="", model="test-model", estimate=0.06)
        assert (ad_hoc.granted, ad_hoc.reason, round(ad_hoc.in_flight, 2)) == (False, "reserve", 0.06)
        brief = later.admit(policy=policy, tree="cron:run-1", job="brief", model="test-model", estimate=0.06)
        assert brief.granted
        later.settle(brief.entry_id, 0.06)
        holder.kill()  # no cleanup runs: SIGKILL on POSIX, TerminateProcess on Windows
        holder.wait()
        # The dead process's booking is given back; the allowance then has room for ad hoc work.
        assert later.admit(policy=policy, tree="session:second", job="", model="test-model", estimate=0.06).granted
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait()


class _Stream:
    """A provider stream; the last chunk carries usage, as stream_options.include_usage makes it."""

    def __init__(self, n=3, usage=SimpleNamespace(prompt_tokens=0, completion_tokens=500)):
        self.chunks = [SimpleNamespace(usage=None)] * (n - 1) + [SimpleNamespace(usage=usage)]
        self.closed = False

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True


def _aux(call, *, streaming=False, model="test-model"):
    from agent.auxiliary_hooks import run_with_aux_hooks

    return run_with_aux_hooks(call, aux_task="title_generation", metadata={}, client=None,
                              kwargs={**REQUEST, "model": model}, provider="custom", model=model,
                              api_mode="chat_completions", streaming=streaming)


def _rows(sr):
    import sqlite3

    conn = sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "plugin-data" / "spend-reserve" / "ledger.db")
    return conn.execute("SELECT kind, state, reason, round(amount, 4), basis FROM entries ORDER BY created").fetchall()


@pytest.mark.parametrize("plugin", [{"daily_usd": 1.0}], indirect=True)
def test_auxiliary_calls_are_admitted_before_they_are_sent_and_settle_once(plugin):
    from agent.auxiliary_hooks import AuxiliaryCallHeld, arun_with_aux_hooks

    sr = _module()
    provider = Provider()
    # Unpriced auxiliary model: held before it is sent, nothing reaches the provider.
    with pytest.raises(AuxiliaryCallHeld, match="no rate is configured"):
        _aux(provider, model="mystery-model")
    assert provider.calls == 0
    # A bare HTTP 429 on an auxiliary call is released as held by the provider.
    with pytest.raises(openai.RateLimitError):
        _aux(Provider(fail=_rate_limited()))
    # A plain call settles at the usage it reported ($0.10).
    _aux(provider)
    # A stream read to the end settles once, at its reported usage ($0.05).
    stream = _aux(lambda: _Stream(), streaming=True)
    assert len(list(stream)) == 3
    stream.close()
    # A stream the caller abandons after one chunk settles once, at its estimate ($0.10).
    partial = _aux(lambda: _Stream(), streaming=True)
    next(iter(partial))
    partial.close()
    # An async attempt settles when awaited.

    async def acall():
        return provider()

    asyncio.run(arun_with_aux_hooks(acall, aux_task="compression", metadata={}, client=None, kwargs=dict(REQUEST),
                                    provider="custom", model="test-model", api_mode="chat_completions"))
    assert _rows(sr) == [("aux", "refused", "unpriced", 0.0, ""), ("aux", "released", "provider_exhausted", 0.0, ""),
                         ("aux", "settled", "", 0.1, "usage"),
                         ("aux", "settled", "", 0.05, "usage"), ("aux", "settled", "", 0.1, "estimate"),
                         ("aux", "settled", "", 0.1, "usage")]
    snap = sr.LEDGER.snapshot(sr._policy())
    assert round(snap["spent"], 2) == 0.35 and snap["settled_at_estimate"] == 1


@pytest.mark.parametrize("plugin", [{"daily_usd": 1.0}], indirect=True)
def test_a_moa_turn_is_booked_once_per_physical_request(plugin):
    """The MoA preset's main-loop request has no wire of its own; the aggregator request it makes
    through the auxiliary relay is the one booking."""
    from hermes_cli.middleware import run_llm_execution_middleware

    sr = _module()
    provider = Provider()
    request = {**REQUEST, "model": "my-preset"}  # the preset name has no rate
    response = run_llm_execution_middleware(request, lambda _req: _aux(provider), session_id="moa-chat",
                                            model="my-preset", provider="moa")
    assert response.usage.completion_tokens == 1000 and provider.calls == 1
    assert _rows(sr) == [("aux", "settled", "", 0.1, "usage")]


@pytest.mark.parametrize("plugin", [{"daily_usd": 0.15}], indirect=True)
def test_a_held_moa_aggregator_ends_the_turn_locally(plugin):
    """An over-allowance aggregator inside a MoA turn ends the turn with the held reply, as a main
    call does, instead of failing it (which would retry it, spend the references again or fall back)."""
    from hermes_cli.middleware import LocalReply, run_llm_execution_middleware

    sr = _module()
    provider = Provider()
    request = {**REQUEST, "model": "my-preset"}

    def moa_turn(_req):
        _aux(provider)  # a reference ($0.10), then the aggregator: the allowance has $0.05 left
        return _aux(provider)

    response = run_llm_execution_middleware(request, moa_turn, session_id="moa-chat", model="my-preset",
                                            provider="moa")
    assert isinstance(response, LocalReply) and response.reason == "daily"
    assert "today's allowance is used up" in response.text and provider.calls == 1
    assert _rows(sr) == [("aux", "settled", "", 0.1, "usage"), ("aux", "refused", "daily", 0.0, "")]
