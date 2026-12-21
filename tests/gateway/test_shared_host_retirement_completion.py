"""Retirement keeps resource ownership through real reconnect cleanup and current config recovery."""
import asyncio
import json

import pytest

from gateway.config import Platform, load_gateway_config
from gateway.run import _async_profile_runtime_scope
from gateway.run_platform_reconcile import PlatformConfigUnreadable, load_platform_config_strict
from tests.gateway.test_shared_host_relay_home_notices import (
    TG_DM, _Teardown, _planned_marker, _queued_reconnect, _retire_host, _tg_home,
)
from tests.waiting import async_wait_until

P = Platform.TELEGRAM


@pytest.mark.asyncio
@pytest.mark.parametrize("slow", ["connect", "disconnect", "late-close"])
async def test_real_reconnect_keeps_claim_until_its_disconnect_finishes(tmp_path, monkeypatch, slow):
    runner, primary, old, retire = _retire_host(tmp_path, monkeypatch)
    old.token = "54321:satellite"
    home = tmp_path / "custom/profiles/worker"
    runner._profile_adapters["worker"].pop(P)
    runner._running, runner._background_tasks, runner._profile_failed_platforms = True, set(), {}
    started, closing, finish, ended = (asyncio.Event() for _ in range(4))
    connect_cancelled, connect_ended = asyncio.Event(), asyncio.Event()
    connect_finish = asyncio.Event()
    settled = []
    handed_back = []
    monkeypatch.setattr(old, "adopt_held_inbound", lambda source: handed_back.extend(source.held), raising=False)

    class Rebuilding(_Teardown):
        token = old.token
        held = ["queued update"]

        async def connect(self, **kw):
            started.set()
            if slow != "disconnect":
                try:
                    await connect_finish.wait()
                except asyncio.CancelledError:
                    connect_cancelled.set()
                    await connect_finish.wait()
                connect_ended.set()
                return True
            await asyncio.Event().wait()

        async def disconnect(self):
            closing.set()
            if slow != "disconnect":
                assert connect_ended.is_set(), "close must follow actual connect settlement"
            if slow == "late-close":
                await finish.wait()  # a real close may respect cancellation rather than swallowing it
            try:
                await finish.wait()
            except asyncio.CancelledError:
                await finish.wait()
            ended.set()

    async def factory(*args):
        return Rebuilding(), True

    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: home)
    monkeypatch.setattr(runner, "_create_adapter_off_loop_probed", factory)
    monkeypatch.setattr(runner, "_configure_profile_adapter", lambda *a: None)
    monkeypatch.setattr(runner, "_run_in_executor_with_context", asyncio.to_thread)
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    runner._schedule_secondary_profile_reconnect("worker", P, old)
    if slow == "late-close":
        monkeypatch.setattr(runner, "_platform_connect_timeout_secs", lambda *a, **kw: 0.01)
    task = runner._profile_failed_platforms["worker"][P]
    try:
        await asyncio.wait_for(started.wait(), 5)
        if slow == "late-close":
            await asyncio.wait_for(connect_cancelled.wait(), 5)
            connect_finish.set()
            await asyncio.wait_for(closing.wait(), 5)
        await retire(_tg_home(enabled=True))  # the CALLER stays bounded, not the resource-owning task
        if slow == "late-close":
            task.cancel()  # a second cancellation cannot detach the owner from its close either
        await (connect_cancelled if slow == "connect" else closing).wait()
        done, _ = await asyncio.wait({task}, timeout=2)
        assert not done, "the reconnect's resource-owning lifetime ended before its disconnect"
        marker = _planned_marker(tmp_path)
        await runner._replay_pending_planned_restart_notification()
        assert not ended.is_set() and runner._held_claim_owners()
        assert P in runner._profile_bot_platforms["worker"] and not primary.sent and marker.exists()
    finally:
        connect_finish.set()
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
    await async_wait_until(lambda: settled)
    await runner._replay_pending_planned_restart_notification()
    assert ended.is_set() and not runner._held_claim_owners()
    assert handed_back == ["queued update"]
    assert (primary.sent, marker.exists()) == ([TG_DM], False)
    runner._running = False


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_waiter", [False, True])
async def test_wedged_reconnect_disconnect_detaches_but_keeps_claim(tmp_path, monkeypatch, cancel_waiter):
    """The real recovery caller must finish even when its partial adapter never closes."""
    runner, _primary, old, _retire = _retire_host(tmp_path, monkeypatch)
    old.token = "54321:satellite"
    home = tmp_path / "custom/profiles/worker"
    runner._profile_adapters["worker"].pop(P)
    runner._running, runner._background_tasks, runner._profile_failed_platforms = True, set(), {}
    closing, finish, ended = (asyncio.Event() for _ in range(3))

    class Wedged(_Teardown):
        token = old.token

        async def connect(self, **kw):
            raise RuntimeError("partial connect failed")

        async def disconnect(self):
            closing.set()
            while not finish.is_set():
                try:
                    await finish.wait()
                except asyncio.CancelledError:
                    continue
            ended.set()

    async def factory(*args):
        return Wedged(), True

    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: home)
    monkeypatch.setattr(runner, "_create_adapter_off_loop_probed", factory)
    monkeypatch.setattr(runner, "_configure_profile_adapter", lambda *a: None)
    monkeypatch.setattr(runner, "_run_in_executor_with_context", asyncio.to_thread)
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: None)
    runner._schedule_secondary_profile_reconnect("worker", P, old)
    task = runner._profile_failed_platforms["worker"][P]
    try:
        await asyncio.wait_for(closing.wait(), 5)
        if cancel_waiter:
            task.cancel()
            asyncio.get_running_loop().call_soon(task.cancel)
        done, _ = await asyncio.wait({task}, timeout=7)
        assert done, "wedged disconnect kept the real reconnect caller alive past its cleanup budget"
        assert not ended.is_set() and runner._held_claim_owners(), "deadline must not release a live credential"
        assert P in runner._profile_bot_platforms["worker"]
    finally:
        runner._running = False
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(ended.wait(), 5)
    await async_wait_until(lambda: not runner._held_claim_owners())


def _clocks(bot, monkeypatch):
    release, ends = {}, {}
    for name in ("cancel_background_tasks", "disconnect"):
        release[name], ends[name] = asyncio.Event(), asyncio.Event()

        async def hold(name=name):
            try:
                await release[name].wait()
            except asyncio.CancelledError:
                await release[name].wait()
            ends[name].set()

        monkeypatch.setattr(bot, name, hold)
    return release, ends


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["local-source", "failed-source", "source-read-error", "syntax-error", "bad-platform-block"])
async def test_completion_revalidates_current_intent_and_valid_absence_recovers(tmp_path, monkeypatch, state):
    from hermes_cli.env_loader import reset_secret_source_cache

    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    bot.token = "54321:satellite"
    home = tmp_path / "custom/profiles/worker"
    release, ends = _clocks(bot, monkeypatch)
    settled = []
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    await retire(_tg_home(enabled=True))
    marker = _planned_marker(tmp_path)
    cfg = _tg_home(enabled=True)
    if state == "local-source":
        cfg["secrets"] = {"command": {"enabled": True,
            "command": 'printf "TELEGRAM_BOT_TOKEN=99999:synthetic\\n"'}}
    elif state in ("failed-source", "source-read-error"):
        cfg["secrets"] = {"command": {"enabled": True, "command": f"cat {home}/source-output"}}
    elif state == "bad-platform-block":
        cfg["platforms"]["telegram"] = ["enabled", "token"]
    (home / "config.yaml").write_text("platforms: [\n" if state == "syntax-error" else json.dumps(cfg))
    failed_reads = []
    if state == "source-read-error":
        from hermes_cli import config_backend
        (home / "source-output").write_text("TELEGRAM_BOT_TOKEN=99999:synthetic\n")
        real_read = config_backend.read_config_doc_readonly

        def fail_once(path):
            if path == home / "config.yaml" and not failed_reads:
                failed_reads.append(path)
                raise OSError("fixture source declaration unavailable")
            return real_read(path)

        monkeypatch.setattr(config_backend, "read_config_doc_readonly", fail_once)
    for name in release:
        release[name].set()
        await ends[name].wait()
    try:
        await async_wait_until(lambda: settled)
        await runner._replay_pending_planned_restart_notification()
        assert P in runner._profile_bot_platforms["worker"] and not runner._held_claim_owners()
        assert not primary.sent and marker.exists()
        runner._running, runner._served_profile_homes = True, {"worker": home}
        runner._served_profile_signatures, runner.pairing_stores = {}, {}
        monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", lambda *a, **kw: [("worker", home)])

        # Suppress installs/hooks, not the production profile reader or hydration/report path.
        monkeypatch.setattr("gateway.run_startup.recover_left_core_in", lambda *a, **kw: [])
        monkeypatch.setattr(runner, "_register_config_hooks", lambda *a, **kw: None)
        monkeypatch.setattr(runner, "_subscribe_plugin_rewire", lambda *a, **kw: None)
        if state in ("failed-source", "source-read-error"):
            frozen = (home / "config.yaml").read_bytes()
            failed_reads.clear()  # a separate one-read outage at the real warm-request boundary
            cached = runner._profile_configs["worker"]
            reply = await runner.answer_platform_reconcile("worker")
            assert not reply["applied"] and reply["reason"] == "config_unreadable"
            assert runner._profile_configs["worker"] is cached
            await runner._replay_pending_planned_restart_notification()
            assert P in runner._profile_bot_platforms["worker"] and not primary.sent and marker.exists()
            (home / "source-output").write_text("TELEGRAM_BOT_TOKEN=99999:synthetic\n")
            async with _async_profile_runtime_scope(home):
                assert load_platform_config_strict().platforms[P].token == "99999:synthetic"
            assert (home / "config.yaml").read_bytes() == frozen
        # Real corrected/removed input must recover through the existing control request.
        (home / "config.yaml").write_text(json.dumps(_tg_home(enabled=True)))
        reset_secret_source_cache(home)
        receipt = await runner.answer_platform_reconcile("worker")
        await runner._replay_pending_planned_restart_notification()
        assert receipt["applied"] and receipt["platforms"]["telegram"] == "not_configured"
        assert (primary.sent, marker.exists()) == ([TG_DM], False)
    finally:
        reset_secret_source_cache(home)


@pytest.mark.asyncio
async def test_three_completion_clocks_finalize_once(tmp_path, monkeypatch):
    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    bot.token = "54321:satellite"
    task, queued_release = await _queued_reconnect(runner, bot)
    release, ends = _clocks(bot, monkeypatch)
    calls = []
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: calls.append(a))
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    await retire(_tg_home(enabled=True))
    marker = _planned_marker(tmp_path)
    queued_release.set()
    for event in release.values():
        event.set()
    await task
    await asyncio.gather(*(event.wait() for event in ends.values()))
    await async_wait_until(lambda: calls)
    await runner._replay_pending_planned_restart_notification()
    assert len(calls) == 1 and not runner._held_claim_owners()
    assert (primary.sent, marker.exists()) == ([TG_DM], False)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["cancel_background_tasks", "disconnect"])
async def test_cancelled_retirement_waiter_releases_only_after_actual_cleanup(tmp_path, monkeypatch, phase):
    runner, _primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    bot.token = "54321:satellite"
    started, finish, ended = (asyncio.Event() for _ in range(3))

    async def disconnect():
        started.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            await finish.wait()
        ended.set()

    monkeypatch.setattr(bot, phase, disconnect)
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 5)
    operation = asyncio.create_task(retire(_tg_home(enabled=True)))
    await started.wait()
    operation.cancel()
    await asyncio.gather(operation, return_exceptions=True)
    assert runner._held_claim_owners()
    if phase == "cancel_background_tasks":
        assert bot.disconnected  # aborting the first stage must not skip the transport close
    finish.set()
    await ended.wait()
    await async_wait_until(lambda: not runner._held_claim_owners())


@pytest.mark.parametrize("user,legacy,managed", [
    ({"platforms": {"telegram": ["enabled"]}}, None, None),
    ({"platforms": {"telegram": None}}, None, None),
    ({"gateway": {"platforms": {"telegram": None}}}, None, None),
    ({"gateway": {"telegram": []}}, None, None),
    ({"telegram": []}, None, None),
    ({"feishu": []}, None, None),
    ({}, {"platforms": []}, None),
    ({}, {"platforms": {"telegram": None}}, None),
    ({}, "{", None),
    ({}, None, {"telegram": []}),
    ({}, None, {"platforms": {"telegram": None}}),
    ({}, None, "platforms: [\n"),
])
def test_strict_reader_rejects_present_malformed_platform_blocks(tmp_path, monkeypatch, user, legacy, managed):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps(user))
    if legacy is not None:
        (tmp_path / "gateway.json").write_text(legacy if isinstance(legacy, str) else json.dumps(legacy))
    if managed is not None:
        policy = tmp_path / "managed"
        policy.mkdir()
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(policy))
        (policy / "config.yaml").write_text(managed if isinstance(managed, str) else json.dumps(managed))
    load_gateway_config()  # permissive startup stays compatible
    with pytest.raises(PlatformConfigUnreadable):
        load_platform_config_strict()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["hydration", "typed-read"])
async def test_unavailable_backend_keeps_both_retirement_and_rescan_fences(tmp_path, monkeypatch, phase):
    from hermes_cli.config_backend import ConfigBackendUnavailable

    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    home = tmp_path / "custom/profiles/worker"
    release, ends = _clocks(bot, monkeypatch)
    settled = []
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    await retire(_tg_home(enabled=True))  # build the real cached config before injecting a typed read failure

    error = ConfigBackendUnavailable("fixture unavailable")
    assert isinstance(error, SystemExit)

    def unavailable(*args, **kwargs):
        raise error

    if phase == "hydration":
        monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", unavailable)
    else:
        from hermes_cli import config_backend
        real_read = config_backend.read_config_doc

        def read(path):
            return unavailable() if path == home / "config.yaml" else real_read(path)

        monkeypatch.setattr(config_backend, "read_config_doc", read)
        monkeypatch.setattr("gateway.run_startup.recover_left_core_in", lambda *a, **kw: [])
        monkeypatch.setattr(runner, "_register_config_hooks", lambda *a, **kw: None)
        monkeypatch.setattr(runner, "_subscribe_plugin_rewire", lambda *a, **kw: None)
    for name in release:
        release[name].set()
        await ends[name].wait()
    await async_wait_until(lambda: settled)
    marker = _planned_marker(tmp_path)
    await runner._replay_pending_planned_restart_notification()
    assert P in runner._profile_bot_platforms["worker"] and not primary.sent and marker.exists()
    cached = runner._profile_configs["worker"]
    runner._running, runner._served_profile_homes = True, {"worker": home}
    runner._served_profile_signatures, runner.pairing_stores = {}, {}
    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", lambda *a, **kw: [("worker", home)])
    receipt = await runner.answer_platform_reconcile("worker")
    await runner._replay_pending_planned_restart_notification()
    assert not receipt["applied"] and runner._profile_configs["worker"] is cached
    assert P in runner._profile_bot_platforms["worker"] and not primary.sent and marker.exists()


@pytest.mark.parametrize("extra", [None, {}])
def test_strict_legacy_reader_preserves_typed_defaults(tmp_path, monkeypatch, extra):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "gateway.json").write_text(json.dumps({"platforms": {"telegram": {
        "enabled": "yes", "token": "99999:synthetic", "reply_to_mode": False, "extra": extra,
    }}}))
    (tmp_path / "config.yaml").write_text("{}")
    stock = load_gateway_config().platforms[P]
    assert stock.enabled and stock.token == "99999:synthetic" and stock.reply_to_mode == "off"
    assert load_platform_config_strict().platforms[P] == stock


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_slow_cooperative_disconnect_closes_before_claim_release(monkeypatch, raises):
    import socket
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    monkeypatch.setattr("gateway.run._ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT", 0.05)
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.05)
    transport, peer = socket.socketpair()
    started, finish, settled = (asyncio.Event() for _ in range(3))
    observations, detached = [], []
    real_detach = runner._detach_secondary_cleanup

    def detach(task):
        detached.append(task)
        real_detach(task)

    monkeypatch.setattr(runner, "_detach_secondary_cleanup", detach)

    def reconcile(*args):
        observations.append((transport.fileno(), bool(runner._held_claim_owners())))
        settled.set()

    class Cooperative:
        async def disconnect(self):
            started.set()
            await finish.wait()
            transport.close()
            if raises:
                raise RuntimeError("close failed after transport closure")

    monkeypatch.setattr(runner, "_schedule_platform_reconcile", reconcile)

    async def recover():
        runner._hold_secondary_claims("worker", P, asyncio.current_task(), (("credential", "unit"), None))
        await runner._safe_adapter_disconnect(Cooperative(), P, reconnect_cleanup=True)

    caller = asyncio.create_task(recover())
    try:
        await asyncio.wait_for(started.wait(), 2)
        done, _ = await asyncio.wait({caller}, timeout=2)
        assert done and caller.cancelled(), "only the reconnect caller ends at its deadline"
        finish.set()
        await asyncio.wait_for(settled.wait(), 2)
        assert observations == [(-1, False)], "claim release/reconcile must follow actual transport close"
        assert not detached[0]._log_traceback, "the disconnect coroutine's exception was not consumed"
        assert isinstance(detached[0].exception(), RuntimeError) if raises else detached[0].result() is None
    finally:
        finish.set()
        await asyncio.gather(caller, return_exceptions=True)
        await async_wait_until(lambda: not runner._held_claim_owners())
        transport.close()
        peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_deadline_completion_consumes_result_before_next_loop_turn(monkeypatch, raises):
    from agent.async_utils import consume_detached_task_result
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    monkeypatch.setattr("gateway.run._ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT", 0.05)
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.05)
    loop = asyncio.get_running_loop()
    cleanup = loop.create_future()
    consumed, settled = [], []
    real_detach = runner._detach_secondary_cleanup

    def detach(task):
        real_detach(task)  # real claim release and reconcile callbacks, at the exact deadline seam
        complete = task.set_exception if raises else task.set_result
        loop.call_soon(complete, RuntimeError("close failed") if raises else None)

    def consume(task):
        consume_detached_task_result(task)
        consumed.append(task)

    monkeypatch.setattr(runner, "_detach_secondary_cleanup", detach)
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    monkeypatch.setattr("gateway.run_adapters_recovery.consume_detached_task_result", consume)
    monkeypatch.setattr("gateway.run_adapters.consume_detached_task_result", consume)

    async def recover():
        runner._hold_secondary_claims("worker", P, asyncio.current_task(), (("credential", "unit"), None))
        await runner._await_adapter_cleanup_with_timeout(cleanup, 0, reconnect_cleanup=True)

    try:
        await asyncio.gather(asyncio.create_task(recover()), return_exceptions=True)
        await async_wait_until(lambda: settled)
        assert consumed == [cleanup], "the deadline result must never escape its registered consumer"
        assert not cleanup._log_traceback, "cleanup exception was left unretrieved"
        assert not runner._held_claim_owners()
    finally:
        if not cleanup.done():
            cleanup.cancel()
        consume_detached_task_result(cleanup)


@pytest.mark.asyncio
async def test_configured_zero_shutdown_finishes_next_adapter_and_clears_maps(monkeypatch):
    from unittest.mock import AsyncMock
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    monkeypatch.setattr("gateway.run._ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT", 0.05)
    monkeypatch.setenv("HERMES_GATEWAY_ADAPTER_DISCONNECT_TIMEOUT", "0")
    started, finish = asyncio.Event(), asyncio.Event()
    closed = []

    class Slow:
        async def cancel_background_tasks(self):
            pass

        async def disconnect(self):
            started.set()
            await finish.wait()
            closed.append("slow")

    class Next(Slow):
        async def disconnect(self):
            closed.append("next")

    secondary = {P: Slow(), Platform.DISCORD: Next()}
    runner.adapters, runner._profile_adapters = {}, {"worker": secondary}
    runner._restart_requested = False
    monkeypatch.setattr(runner, "_finalize_shutdown_agents", AsyncMock())
    monkeypatch.setattr(runner, "_cancel_process_completion_batch_tasks", AsyncMock())
    ctx = runner._StopContext(deferred_count=lambda: 0)
    operation = asyncio.create_task(runner._stop_finalize_agents_and_adapters(ctx))
    try:
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.wait({operation}, timeout=2)  # zero on main joins actual completion, not a reconnect deadline
        finish.set()
        result = await asyncio.gather(operation, return_exceptions=True)
        assert result == [None], "ordinary shutdown must not synthesize caller cancellation"
        assert closed == ["slow", "next"]
        assert not secondary and not runner._profile_adapters
    finally:
        finish.set()
        await asyncio.gather(operation, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, 0.05])
async def test_ordinary_disconnect_propagates_real_caller_cancellation(monkeypatch, timeout):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    monkeypatch.setattr("gateway.run._ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT", 0.05)
    monkeypatch.setenv("HERMES_GATEWAY_ADAPTER_DISCONNECT_TIMEOUT", str(timeout))
    started, finish, ended = (asyncio.Event() for _ in range(3))

    class Cooperative:
        async def disconnect(self):
            started.set()
            try:
                await finish.wait()
            finally:
                ended.set()

    caller = asyncio.create_task(runner._safe_adapter_disconnect(Cooperative(), P))
    try:
        await asyncio.wait_for(started.wait(), 2)
        caller.cancel()
        done, _ = await asyncio.wait({caller}, timeout=2)
        assert done and caller.cancelled()
    finally:
        finish.set()
        await asyncio.gather(caller, return_exceptions=True)
        await asyncio.wait_for(ended.wait(), 2)


@pytest.mark.parametrize("raw", ["inf", "-inf", "nan", "1e9999"])
def test_nonfinite_disconnect_timeout_uses_finite_default(monkeypatch, raw):
    from gateway.run import GatewayRunner, _ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT

    monkeypatch.setenv("HERMES_GATEWAY_ADAPTER_DISCONNECT_TIMEOUT", raw)
    runner = object.__new__(GatewayRunner)
    assert runner._env_timeout_override("HERMES_GATEWAY_ADAPTER_DISCONNECT_TIMEOUT", finite=True) is None
    assert runner._adapter_disconnect_timeout_secs() == _ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT
