"""Tests for the opt-in parallel callback fan-out (``plugins.parallel_hook_callbacks``).

The fan-out must be invisible except for timing: results collected in registration order, each
callback under its own bounded worker with its own isolation and failure report, and - for
callbacks that read profile secrets - the caller's contextvars scope carried into the pool thread.
"""

import contextvars
import logging
import threading

import pytest

from hermes_cli.plugins import PluginManager


def _manager(monkeypatch, *, parallel: bool, timeout: float = 5.0):
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: timeout)
    monkeypatch.setattr("hermes_cli.plugins._resolve_parallel_hook_callbacks", lambda: parallel)
    return PluginManager()


def _post_call(mgr, **extra):
    return mgr.invoke_hook("post_tool_call", tool_name="terminal", args={}, result="{}", **extra)


def test_default_is_serial(monkeypatch):
    """Without the opt-in a later callback has not started when an earlier one returns."""
    mgr = _manager(monkeypatch, parallel=False)
    second_started = threading.Event()
    saw_second = []

    def first(**_kwargs):
        saw_second.append(second_started.wait(timeout=0.5))
        return "first"

    def second(**_kwargs):
        second_started.set()
        return "second"

    mgr._hooks["post_tool_call"] = [first, second]

    assert _post_call(mgr) == ["first", "second"]
    assert saw_second == [False]


def test_opt_in_runs_callbacks_at_the_same_time(monkeypatch):
    """With the opt-in both callbacks make progress before either finishes."""
    mgr = _manager(monkeypatch, parallel=True)
    second_started = threading.Event()
    saw_second = []

    def first(**_kwargs):
        saw_second.append(second_started.wait(timeout=2.0))
        return "first"

    def second(**_kwargs):
        second_started.set()
        return "second"

    mgr._hooks["post_tool_call"] = [first, second]

    assert _post_call(mgr) == ["first", "second"]
    assert saw_second == [True]


def test_opt_in_accepts_in_registration_order_not_completion_order(monkeypatch):
    """A callback registered first but finishing last still comes first in the results."""
    mgr = _manager(monkeypatch, parallel=True)
    gate = threading.Barrier(2)
    second_finished = threading.Event()

    def first(**_kwargs):
        gate.wait(timeout=2.0)
        second_finished.wait(timeout=2.0)
        return "first"

    def second(**_kwargs):
        gate.wait(timeout=2.0)
        second_finished.set()
        return "second"

    mgr._hooks["post_tool_call"] = [first, second]

    assert _post_call(mgr) == ["first", "second"]


def test_opt_in_carries_the_calling_context_into_each_callback(monkeypatch):
    """The pool thread starts with an empty context: the caller's scope must be copied per callback.

    On the multiplexing gateway that scope is the profile's secret scope (agent.secret_scope); a hook
    that reads a secret without it raises UnscopedSecretError and, fail-closed, blocks every tool call.
    """
    scope = contextvars.ContextVar("hermes_test_parallel_scope", default="missing")
    token = scope.set("profile-scope")
    try:
        mgr = _manager(monkeypatch, parallel=True)
        gate = threading.Barrier(2)

        def alpha(**_kwargs):
            gate.wait(timeout=2.0)
            return scope.get()

        def beta(**_kwargs):
            gate.wait(timeout=2.0)
            return scope.get()

        mgr._hooks["post_tool_call"] = [alpha, beta]

        assert _post_call(mgr) == ["profile-scope", "profile-scope"]
    finally:
        scope.reset(token)


def test_opt_in_isolates_failures_and_timeouts(monkeypatch, caplog):
    """A raising and a hung callback are reported and skipped; the others keep their order."""
    mgr = _manager(monkeypatch, parallel=True, timeout=0.4)
    release = threading.Event()
    finished = threading.Event()

    def ok_first(**_kwargs):
        return "1"

    def boom(**_kwargs):
        raise RuntimeError("parallel plugin blew up")

    def hung(**_kwargs):
        release.wait(timeout=30.0)  # the bounded worker abandons it at the timeout
        return "late"

    def ok_last(**_kwargs):
        finished.set()
        return "4"

    mgr._hooks["post_tool_call"] = [ok_first, boom, hung, ok_last]

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        results = _post_call(mgr)
    release.set()

    assert finished.is_set()
    assert results == ["1", "4"]
    assert "parallel plugin blew up" in caplog.text
    assert "timed out after 0.4s" in caplog.text


def test_pre_tool_call_stays_serial_even_when_opted_in(monkeypatch):
    """The policy hook shares one mutable args dict across native callbacks: never fan it out."""
    mgr = _manager(monkeypatch, parallel=True)
    second_started = threading.Event()
    saw_second = []

    def guard(**_kwargs):
        saw_second.append(second_started.wait(timeout=0.5))
        return {"action": "approve"}

    def later(**_kwargs):
        second_started.set()

    mgr._hooks["pre_tool_call"] = [guard, later]

    results = mgr.invoke_hook("pre_tool_call", tool_name="terminal", args={})

    assert saw_second == [False]
    assert {"action": "approve"} in results


def test_transform_hook_stays_serial_even_when_opted_in(monkeypatch):
    """A transform feeds the first usable answer into the next callback: the serial order is the contract."""
    mgr = _manager(monkeypatch, parallel=True)
    second_started = threading.Event()
    saw_second = []

    def first(**_kwargs):
        saw_second.append(second_started.wait(timeout=0.5))
        return "A"

    def second(**_kwargs):
        second_started.set()
        return "B"

    mgr._hooks["transform_tool_result"] = [first, second]

    assert mgr.invoke_hook("transform_tool_result", tool_name="terminal", args={}, result="raw") == ["A", "B"]
    assert saw_second == [False]


def test_same_callback_registered_twice_stays_serial(monkeypatch):
    """The bounded worker's running gate is keyed by the callback object: two concurrent copies of the
    same callable would read as "still running" and the second would be skipped. Both must answer."""
    mgr = _manager(monkeypatch, parallel=True)
    answers = []

    def same(**_kwargs):
        answers.append("answer")
        return "answer"

    mgr._hooks["post_tool_call"] = [same, same]

    assert _post_call(mgr) == ["answer", "answer"]
    assert answers == ["answer", "answer"]


@pytest.fixture()
def config_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("plugins:\n  parallel_hook_callbacks: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli import config as cfgmod

    cfgmod._LOAD_CONFIG_CACHE.clear()
    cfgmod._RAW_CONFIG_CACHE.clear()
    yield home
    cfgmod._LOAD_CONFIG_CACHE.clear()
    cfgmod._RAW_CONFIG_CACHE.clear()


def test_resolver_reads_the_plugins_option(config_home):
    from hermes_cli.plugins import _resolve_parallel_hook_callbacks

    assert _resolve_parallel_hook_callbacks() is True


def test_resolver_defaults_off_and_rejects_non_booleans(config_home):
    from hermes_cli import config as cfgmod
    from hermes_cli.plugins import _resolve_parallel_hook_callbacks

    (config_home / "config.yaml").write_text("plugins:\n  load_timeout_seconds: 10\n", encoding="utf-8")
    cfgmod._LOAD_CONFIG_CACHE.clear()
    cfgmod._RAW_CONFIG_CACHE.clear()
    assert _resolve_parallel_hook_callbacks() is False

    (config_home / "config.yaml").write_text('plugins:\n  parallel_hook_callbacks: "yes"\n', encoding="utf-8")
    cfgmod._LOAD_CONFIG_CACHE.clear()
    cfgmod._RAW_CONFIG_CACHE.clear()
    assert _resolve_parallel_hook_callbacks() is False


def test_held_transform_llm_output_stays_serial(monkeypatch):
    """A held transform has Delivery.field cleared, but it is still a transform: never fan it out."""
    from hermes_cli.plugin_sdk.delivery import Delivery
    from hermes_cli.plugins_dispatch import _parallel_hook_eligible

    _manager(monkeypatch, parallel=True)
    held = Delivery("transform_llm_output", [lambda **_k: "A", lambda **_k: "B"],
                    {"response_text": "raw"}, held=True)
    assert held.field is None
    assert not _parallel_hook_eligible(held, 5.0)


def test_run_held_transforms_native_stays_serial(monkeypatch):
    """run_held_transforms builds a held Delivery; two native holders must still run one after another."""
    mgr = _manager(monkeypatch, parallel=True)
    second_started = threading.Event()
    saw_second = []

    def first(**_kwargs):
        saw_second.append(second_started.wait(timeout=0.5))
        return "A"

    def second(**_kwargs):
        second_started.set()
        return "B"

    assert mgr.run_held_transforms((first, second), response_text="raw") == ("A", False)
    assert saw_second == [False]


def test_fail_closed_policy_hooks_are_never_parallel(monkeypatch):
    """Every hook in the fail-closed policy set shares mutable args: derive exclusion from the set."""
    from hermes_cli.plugin_sdk.delivery import Delivery
    from hermes_cli.plugins_dispatch import _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS, _parallel_hook_eligible

    _manager(monkeypatch, parallel=True)
    assert "pre_tool_call" in _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS
    for name in sorted(_HOOK_TIMEOUT_FAIL_CLOSED_HOOKS):
        delivery = Delivery(name, [lambda **_k: None, lambda **_k: None], {"args": {}})
        assert not _parallel_hook_eligible(delivery, 5.0)


def test_early_base_exception_does_not_wait_for_other_callbacks(monkeypatch):
    """A callback raising KeyboardInterrupt aborts the caller at once; a hung sibling is abandoned,
    not joined (the pool context manager this replaced waited for the sibling's full timeout)."""
    import time

    mgr = _manager(monkeypatch, parallel=True, timeout=5.0)
    release = threading.Event()

    def interrupts(**_kwargs):
        raise KeyboardInterrupt

    def blockers(**_kwargs):
        release.wait(timeout=3.0)
        return "late"

    mgr._hooks["post_tool_call"] = [interrupts, blockers]
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            _post_call(mgr)
    finally:
        release.set()
    assert time.monotonic() - started < 1.0
