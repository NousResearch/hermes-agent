"""Tests for the opt-in parallel callback fan-out (``plugins.parallel_hook_callbacks``).

The fan-out must be invisible except for timing: results collected in registration order, each
callback under its own bounded worker with its own isolation and failure report, and - for
callbacks that read profile secrets - the caller's contextvars scope carried into each worker.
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
    second_started = threading.Event()
    second_worker = []

    def first(**_kwargs):
        assert second_started.wait(timeout=3)
        # A signal sent inside second() precedes its return. Wait for the
        # worker itself so completion order is guaranteed to be reversed.
        second_worker[0].join(timeout=3)
        assert not second_worker[0].is_alive()
        return "first"

    def second(**_kwargs):
        second_worker.append(threading.current_thread())
        second_started.set()
        return "second"

    mgr._hooks["post_tool_call"] = [first, second]

    assert _post_call(mgr) == ["first", "second"]


def test_opt_in_carries_the_calling_context_into_each_callback(monkeypatch):
    """Each worker needs its own copy of the caller's context.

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
    mgr = _manager(monkeypatch, parallel=True, timeout=2)
    release = threading.Event()
    finished = threading.Event()
    workers = []

    def ok_first(**_kwargs):
        return "1"

    def boom(**_kwargs):
        raise RuntimeError("parallel plugin blew up")

    def hung(**_kwargs):
        workers.append(threading.current_thread())
        release.wait(timeout=30.0)
        return "late"

    def ok_last(**_kwargs):
        finished.set()
        return "4"

    mgr._hooks["post_tool_call"] = [ok_first, boom, hung, ok_last]
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            results = _post_call(mgr)
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
            assert not worker.is_alive()

    assert finished.is_set() and len(workers) == 1
    assert results == ["1", "4"]
    assert "parallel plugin blew up" in caplog.text
    assert "timed out after 2s" in caplog.text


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
    mgr = PluginManager()
    both = threading.Barrier(2, timeout=5)

    def observer(**kw):
        both.wait()
        return "ok"

    mgr._hooks["post_tool_call"] = [observer, lambda **kw: observer()]
    assert _post_call(mgr) == ["ok", "ok"]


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
    mgr = _manager(monkeypatch, parallel=True, timeout=15.0)
    release = threading.Event()
    entered = threading.Event()
    workers = []

    def interrupts(**_kwargs):
        assert entered.wait(timeout=5)
        raise KeyboardInterrupt

    def blockers(**_kwargs):
        workers.append(threading.current_thread())
        entered.set()
        release.wait(timeout=10)
        return "late"

    mgr._hooks["post_tool_call"] = [interrupts, blockers]
    try:
        with pytest.raises(KeyboardInterrupt):
            _post_call(mgr)
        # Observe the sibling still blocked instead of timing a loaded machine.
        assert len(workers) == 1 and workers[0].is_alive()
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
            assert not worker.is_alive()


@pytest.mark.parametrize("error", [ValueError, SystemExit])
def test_failed_sdk_edit_is_isolated_with_parallelism_off(monkeypatch, caplog, error):
    from hermes_cli.plugin_sdk.delivery import Delivery, SdkCallback, event_delivered
    from hermes_sdk.hooks import tool

    class BadEdit(dict):
        def get(self, *args, **kwargs):
            raise error("cannot accept edit")

    def edit(event, session):
        event_delivered()
        return BadEdit(action="modify", args={})

    mgr = _manager(monkeypatch, parallel=False)
    editor = SdkCallback(edit, tool.edit_args)
    delivery = Delivery("pre_tool_call", [editor, lambda **kw: "next"], {"tool_name": "terminal", "args": {}})
    failed = []
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        answers = mgr._run_hook_callbacks(delivery, failed)
    # Delivery can also emit its final normalized arguments after the native answer.
    assert answers[0]["action"] == "block" and "cannot accept edit" in answers[0]["message"]
    assert answers[1] == "next" and failed == [editor]
    assert delivery.payload["args"] == {}
    assert "cannot accept edit" in caplog.text


def test_parallel_option_is_registered_and_off_by_default(config_home):
    from hermes_cli.config import DEFAULT_CONFIG, load_config_readonly
    from hermes_cli.web_server_config import CONFIG_SCHEMA

    assert DEFAULT_CONFIG["plugins"].get("parallel_hook_callbacks") is False
    field = CONFIG_SCHEMA["plugins.parallel_hook_callbacks"]
    assert field["type"] == "boolean" and "independent" in field["description"].lower()
    assert load_config_readonly()["plugins"]["parallel_hook_callbacks"] is True


def test_many_callbacks_share_a_bounded_window_without_scheduler_threads(monkeypatch):
    mgr = _manager(monkeypatch, parallel=True)
    started = []
    start = threading.Thread.start
    lock = threading.Lock()
    active = peak = 0
    group = threading.Barrier(4, timeout=5)

    def track(thread):
        if thread.name.startswith("hermes-hook-"):
            started.append(thread)
        return start(thread)

    def callback(index):
        def observe(**_kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(active, peak)
            try:
                group.wait()
                return index
            finally:
                with lock:
                    active -= 1

        return observe

    monkeypatch.setattr(threading.Thread, "start", track)
    mgr._hooks["post_tool_call"] = [callback(i) for i in range(12)]
    assert _post_call(mgr) == list(range(12))
    assert len(started) == 12 and all(t.daemon for t in started)
    assert peak == 4


@pytest.mark.parametrize("error", [RuntimeError, OSError])
def test_failed_parallel_start_releases_the_gate_and_keeps_siblings(monkeypatch, caplog, error):
    mgr = _manager(monkeypatch, parallel=True)
    start = threading.Thread.start
    attempts = []

    def fail_second(thread):
        if thread.name.startswith("hermes-hook-"):
            attempts.append(thread)
            if len(attempts) == 2:
                raise error("no more threads")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_second)
    mgr._hooks["post_tool_call"] = [lambda **kw: 1, lambda **kw: 2, lambda **kw: 3]
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert _post_call(mgr) == [1, 3]
    assert "no more threads" in caplog.text
    assert _post_call(mgr) == [1, 2, 3]
    assert not mgr._hook_running_callbacks


def test_opt_in_with_timeout_disabled_runs_inline(monkeypatch):
    mgr = _manager(monkeypatch, parallel=True, timeout=0)
    mgr._hooks["post_tool_call"] = [lambda **kw: threading.get_ident(), lambda **kw: threading.get_ident()]
    assert _post_call(mgr) == [threading.get_ident()] * 2


def test_mixed_sdk_and_native_delivery_stays_serial(monkeypatch):
    from hermes_cli.plugin_sdk.delivery import Delivery, SdkCallback, event_delivered
    from hermes_cli.plugins_dispatch import _parallel_hook_eligible
    from hermes_sdk.hooks import tool

    mgr = _manager(monkeypatch, parallel=True)
    seen = []

    def observe(event, session):
        event_delivered()
        seen.append((event.tool_name, session))

    mgr._hooks["post_tool_call"] = [lambda **kw: seen.append("first"), SdkCallback(observe, tool.finished),
                                    lambda **kw: seen.append("last")]
    assert not _parallel_hook_eligible(Delivery("post_tool_call", mgr._hooks["post_tool_call"], {}), 5)
    assert _post_call(mgr, session_id="demo") == []
    assert seen == ["first", ("terminal", "demo"), "last"]


@pytest.mark.parametrize("interrupt", [False, True])
def test_abandoned_worker_never_enters_callback(monkeypatch, caplog, interrupt):
    """Give a worker its first CPU time only after timeout or interrupted collection."""
    mgr = _manager(monkeypatch, parallel=True, timeout=2)
    delayed = []
    start = threading.Thread.start
    calls = []

    def first(**kw):
        if interrupt:
            raise KeyboardInterrupt
        return "ok"

    def late(**kw):
        calls.append("late")

    def defer(thread):
        if thread.name == "hermes-hook-late":
            delayed.append(thread)
        else:
            start(thread)

    monkeypatch.setattr(threading.Thread, "start", defer)
    mgr._hooks["post_tool_call"] = [first, late]
    if interrupt:
        with pytest.raises(KeyboardInterrupt) as caught:
            _post_call(mgr)
        # The exception still owns its traceback: cleanup must not depend on GC.
        assert caught.value is not None
    else:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            assert _post_call(mgr) == ["ok"]
    worker, = delayed
    start(worker)
    worker.join(timeout=5)
    assert not worker.is_alive() and not calls
    if not interrupt:
        assert "expired before" in caplog.text and "late" in caplog.text
    assert not mgr._hook_running_callbacks and not mgr._hook_abandoned
    assert not mgr._hook_timeout_suppressed_until


def test_signature_preparation_cannot_outlive_launch_deadline(monkeypatch, caplog):
    from types import SimpleNamespace

    from hermes_cli import plugins_dispatch as dispatch

    mgr = _manager(monkeypatch, parallel=True)
    clock = [100.0]
    called = []

    class SlowSignature:
        @property
        def __signature__(self):
            clock[0] += 10.0

        def __call__(self, **kw):
            called.append(True)

    monkeypatch.setattr(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    mgr._hooks["post_tool_call"] = [SlowSignature(), lambda **kw: None]
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert _post_call(mgr) == []
    assert not called and "expired before" in caplog.text


def test_collecting_later_does_not_extend_an_already_started_callback(monkeypatch, caplog):
    from types import SimpleNamespace

    from hermes_cli import plugins_dispatch as dispatch

    mgr = _manager(monkeypatch, parallel=True)
    clock = [100.0]
    entered = threading.Barrier(2, timeout=5)
    first_blocked = threading.Event()
    second_done = threading.Event()

    def first(**kw):
        entered.wait()
        first_blocked.set()
        assert second_done.wait(timeout=5)
        return "first late"

    def second(**kw):
        entered.wait()
        assert first_blocked.wait(timeout=5)
        clock[0] += 10.0
        second_done.set()
        return "second late"

    monkeypatch.setattr(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    mgr._hooks["post_tool_call"] = [first, second]
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert _post_call(mgr) == []
    assert caplog.text.count("timed out after") == 2


def test_interrupted_worker_start_does_not_leave_a_running_gate(monkeypatch):
    mgr = _manager(monkeypatch, parallel=True)
    start = threading.Thread.start

    def interrupt(thread):
        if thread.name == "hermes-hook-later":
            raise KeyboardInterrupt
        start(thread)

    def later(**kw):
        return 2

    mgr._hooks["post_tool_call"] = [lambda **kw: 1, later]
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _post_call(mgr)
    # The first callback may still be unwinding. Only the failed admission is retried.
    mgr._hooks["post_tool_call"] = [lambda **kw: 1, later]
    assert _post_call(mgr) == [1, 2]


def test_interruption_before_launch_preserves_parallel_capacity(monkeypatch):
    """Cancel the second admission before it has a worker to return its slot."""
    import time
    from types import SimpleNamespace

    from hermes_cli import plugins_dispatch as dispatch

    mgr = _manager(monkeypatch, parallel=True)
    caller = threading.current_thread()
    admissions = 0

    def interrupt_second():
        nonlocal admissions
        if threading.current_thread() is caller:
            admissions += 1
            if admissions == 2:
                raise KeyboardInterrupt
        return time.monotonic()

    mgr._hooks["post_tool_call"] = [lambda: 1, lambda: 2]
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "time", SimpleNamespace(monotonic=interrupt_second))
        with pytest.raises(KeyboardInterrupt) as caught:
            _post_call(mgr)

    # Verify observable capacity, not a private semaphore counter. Keep the
    # traceback alive: recovery must not depend on garbage collection.
    rendezvous = threading.Barrier(4, timeout=3)
    mgr._hooks["post_tool_call"] = [lambda: rendezvous.wait() for _ in range(4)]
    assert sorted(_post_call(mgr)) == list(range(4))
    assert caught.value is not None


@pytest.mark.parametrize("name", ["pre_llm_call", "pre_verify", "pre_background_review", "post_gateway_admission"])
def test_control_directives_never_overlap(monkeypatch, name):
    from hermes_cli.plugin_sdk.delivery import Delivery
    from hermes_cli.plugins_dispatch import _parallel_hook_eligible

    _manager(monkeypatch, parallel=True)
    callbacks = [lambda: None, lambda: None]
    assert _parallel_hook_eligible(Delivery("post_tool_call", callbacks, {}), 5)
    assert not _parallel_hook_eligible(Delivery(name, callbacks, {}), 5)


def test_timely_result_survives_delayed_gate_cleanup(monkeypatch, caplog):
    """The worker has returned; only its bookkeeping is held past the deadline."""
    from types import SimpleNamespace

    from hermes_cli import plugins_dispatch as dispatch

    mgr = _manager(monkeypatch, parallel=True)
    original_lock = mgr._hook_timeout_lock
    delayed = threading.Event()
    resume = threading.Event()
    finished = threading.Event()
    clock = [100.0]
    worker = []

    class BusyLock:
        def __enter__(self):
            if finished.is_set() and threading.current_thread() is worker[0]:
                delayed.set()
                assert resume.wait(timeout=10)
            original_lock.acquire()

        def __exit__(self, *exc):
            original_lock.release()

    def quick():
        worker.append(threading.current_thread())
        finished.set()
        return "timely"

    def first():
        assert delayed.wait(timeout=5)
        clock[0] += 10
        return "overdue"

    monkeypatch.setattr(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(mgr, "_hook_timeout_lock", BusyLock())
    mgr._hooks["post_tool_call"] = [first, quick]
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            assert _post_call(mgr) == ["timely"]
        assert caplog.text.count("timed out after") == 1
        assert ("post_tool_call", id(quick)) not in mgr._hook_timeout_suppressed_until
    finally:
        resume.set()
        for thread in worker:
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert not mgr._hook_abandoned and not mgr._hook_running_callbacks


def test_interruption_registering_worker_does_not_leave_a_running_gate(monkeypatch):
    """Cancel after the running token is visible but before the daemon can start."""
    mgr = _manager(monkeypatch, parallel=True)

    def later():
        return 2

    class InterruptOnce(dict):
        armed = True

        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if key[1] == id(later) and self.armed:
                self.armed = False
                raise KeyboardInterrupt

    mgr._hook_running_callbacks = InterruptOnce()
    mgr._hooks["post_tool_call"] = [lambda: 1, later]
    with pytest.raises(KeyboardInterrupt):
        _post_call(mgr)
    mgr._hooks["post_tool_call"] = [lambda: 1, later]
    assert _post_call(mgr) == [1, 2]
