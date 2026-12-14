"""spend-reserve, loaded through real plugin discovery and driven through the real llm_execution
middleware chain: a counting fake provider stands in for the network."""

import contextvars
import json
import threading

import pytest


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


class Provider:
    """Counts calls that reached it; optionally fails them."""

    def __init__(self, fail=None):
        self.calls, self.fail, self.lock = 0, fail, threading.Lock()

    def __call__(self, request):
        with self.lock:
            self.calls += 1
        if self.fail:
            raise self.fail
        from types import SimpleNamespace
        return SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=0, completion_tokens=1000))


def call(provider, session_id="chat"):
    from hermes_cli.middleware import run_llm_execution_middleware

    request = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1000}
    response = run_llm_execution_middleware(request, provider, session_id=session_id, model="test-model")
    content = response.choices[0].message.content if response.choices else ""
    return "held" if content.startswith("Held") else "ran"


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

    import importlib
    sr = importlib.import_module(get_module_name())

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
        # The provider is out of quota: the job is held by the provider, its reserve stays kept.
        exhausted = Provider(fail=RuntimeError("429 quota exceeded"))
        with pytest.raises(RuntimeError):
            call(exhausted, "cron-session")
        status = sr.render_status(sr.LEDGER.snapshot(sr._policy()), sr._policy())
        assert "brief  reserve $0.40 | used $0.00 | kept $0.40" in status
        assert "provider capacity is not guaranteed" in status
        # Once the provider answers, the brief still gets its whole reserve.
        assert [call(provider, "cron-session") for _ in range(4)] == ["ran"] * 4
    finally:
        exit_cron_execution(token)
    assert provider.calls == 10


def get_module_name():
    import sys

    return next(name for name, mod in sys.modules.items()
                if name.endswith("spend_reserve") or getattr(mod, "PLUGIN_NAME", None) == "spend-reserve")
