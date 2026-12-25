"""Tests for bounded Feishu WebSocket reconnect attempts (ws_resilience)."""

import asyncio
import sys
import time
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

from plugins.platforms.feishu.ws_resilience import (
    DEFAULT_HTTP_TIMEOUT,
    FeishuWSReconnectGuard,
    _RequestsProxy,
    install_http_timeout,
)


class _StubWSClient:
    """Minimal stand-in for ``lark_oapi.ws.Client`` reconnect surface."""

    def __init__(self, try_connect_impl, reconnect_impl=None):
        self._try_connect_calls = 0

        async def _try_connect(cnt):
            self._try_connect_calls += 1
            return await try_connect_impl(cnt)

        async def _reconnect():
            if reconnect_impl is not None:
                return await reconnect_impl()
            raise RuntimeError("unable to connect to the server after trying 3 times")

        self._try_connect = _try_connect
        self._reconnect = _reconnect
        self.original_try_connect = _try_connect
        self.original_reconnect = _reconnect


class TestFeishuWSReconnectGuard(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_timed_out_attempt_returns_false_instead_of_hanging(self):
        async def hang(_cnt):
            await asyncio.sleep(5)
            return True

        client = _StubWSClient(hang)
        statuses = []
        guard = FeishuWSReconnectGuard(
            client,
            attempt_timeout=0.05,
            status_fn=statuses.append,
            exit_fn=lambda _c: None,
        )
        self.assertTrue(guard.install())

        started = time.monotonic()
        result = self._run(client._try_connect(0))
        elapsed = time.monotonic() - started

        self.assertFalse(result)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(guard.consecutive_failures, 1)
        self.assertTrue(any("timed out" in s for s in statuses))

    def test_success_resets_failure_counter_and_reports_recovery(self):
        outcomes = [False, False, True]

        async def flaky(_cnt):
            return outcomes.pop(0)

        client = _StubWSClient(flaky)
        statuses = []
        guard = FeishuWSReconnectGuard(
            client,
            attempt_timeout=1.0,
            max_consecutive_failures=5,
            status_fn=statuses.append,
            exit_fn=lambda _c: None,
        )
        guard.install()

        async def drive():
            self.assertFalse(await client._try_connect(0))
            self.assertFalse(await client._try_connect(1))
            self.assertEqual(guard.consecutive_failures, 2)
            self.assertTrue(await client._try_connect(2))

        self._run(drive())
        self.assertEqual(guard.consecutive_failures, 0)
        self.assertFalse(guard.exit_triggered)
        self.assertIn("Feishu WebSocket reconnected", statuses[-1])

    def test_exits_after_max_consecutive_failures(self):
        async def always_fail(_cnt):
            return False

        client = _StubWSClient(always_fail)
        exits = []
        guard = FeishuWSReconnectGuard(
            client,
            attempt_timeout=1.0,
            max_consecutive_failures=3,
            status_fn=lambda _s: None,
            exit_fn=exits.append,
        )
        guard.install()

        async def drive():
            for i in range(5):
                await client._try_connect(i)

        self._run(drive())
        self.assertEqual(exits, [1])  # exits exactly once, not on every later failure
        self.assertTrue(guard.exit_triggered)

    def test_sdk_reconnect_giving_up_retries_then_exits(self):
        async def ok(_cnt):
            return True

        attempts = {"n": 0}

        async def reconnect_gives_up():
            attempts["n"] += 1
            raise RuntimeError("unable to connect to the server after trying 3 times")

        client = _StubWSClient(ok, reconnect_gives_up)
        exits = []

        def exit_fn(code):
            exits.append(code)
            raise SystemExit(code)

        guard = FeishuWSReconnectGuard(
            client,
            attempt_timeout=1.0,
            max_consecutive_failures=2,
            retry_delay=0.01,
            status_fn=lambda _s: None,
            exit_fn=exit_fn,
        )
        guard.install()

        with self.assertRaises(SystemExit):
            self._run(client._reconnect())
        self.assertEqual(exits, [1])
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(guard.consecutive_failures, 2)

    def test_reconnect_recovers_after_sdk_loop_error(self):
        calls = {"n": 0}

        async def try_connect(_cnt):
            return True

        async def reconnect_raises_once():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("unable to connect to the server")
            return None

        client = _StubWSClient(try_connect, reconnect_raises_once)
        exits = []
        guard = FeishuWSReconnectGuard(
            client,
            attempt_timeout=1.0,
            max_consecutive_failures=5,
            retry_delay=0.01,
            status_fn=lambda _s: None,
            exit_fn=exits.append,
        )
        guard.install()

        self._run(client._reconnect())
        self.assertEqual(calls["n"], 2)
        self.assertEqual(exits, [])
        self.assertFalse(guard.exit_triggered)

    def test_uninstall_restores_original_methods(self):
        async def ok(_cnt):
            return True

        client = _StubWSClient(ok)
        guard = FeishuWSReconnectGuard(
            client, status_fn=lambda _s: None, exit_fn=lambda _c: None
        )
        self.assertTrue(guard.install())
        self.assertIsNot(client._try_connect, client.original_try_connect)
        guard.uninstall()
        self.assertIs(client._try_connect, client.original_try_connect)
        self.assertIs(client._reconnect, client.original_reconnect)

    def test_install_returns_false_when_sdk_shape_unknown(self):
        guard = FeishuWSReconnectGuard(SimpleNamespace(), status_fn=lambda _s: None)
        self.assertFalse(guard.install())


class TestInstallHTTPTimeout(unittest.TestCase):
    def test_post_gets_default_timeout_and_explicit_values_survive(self):
        calls = []

        def post(url, **kwargs):
            calls.append((url, kwargs))
            return "ok"

        module = ModuleType("lark_oapi.ws.client")
        original_requests = SimpleNamespace(post=post, get=lambda *_a, **_k: "get")
        module.requests = original_requests

        restore = install_http_timeout(module)
        self.assertEqual(module.requests.post("http://x"), "ok")
        self.assertEqual(calls[0][1]["timeout"], DEFAULT_HTTP_TIMEOUT)
        module.requests.post("http://x", timeout=(1, 2))
        self.assertEqual(calls[1][1]["timeout"], (1, 2))
        self.assertEqual(module.requests.get(), "get")

        restore()
        self.assertIs(module.requests, original_requests)
        # restore is idempotent
        restore()
        self.assertIs(module.requests, original_requests)

    def test_module_without_requests_is_noop(self):
        module = ModuleType("lark_oapi.ws.client")
        restore = install_http_timeout(module)
        restore()  # must not raise

    def test_install_is_idempotent(self):
        calls = []

        module = ModuleType("lark_oapi.ws.client")
        module.requests = SimpleNamespace(post=lambda *a, **k: calls.append(k) or "ok")

        restore = install_http_timeout(module)
        proxy = module.requests
        restore_second = install_http_timeout(module)
        self.assertIs(module.requests, proxy)
        module.requests.post("http://x")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["timeout"], DEFAULT_HTTP_TIMEOUT)
        restore_second()  # no-op restore must not undo the first install
        self.assertIs(module.requests, proxy)
        restore()
        self.assertIsNot(module.requests, proxy)


class TestWSSettings(unittest.TestCase):
    def test_load_settings_defaults_and_overrides(self):
        from plugins.platforms.feishu.adapter import FeishuAdapter

        defaults = FeishuAdapter._load_settings({})
        self.assertEqual(defaults.ws_connect_timeout, 30)
        self.assertEqual(defaults.ws_max_reconnect_failures, 5)

        custom = FeishuAdapter._load_settings({
            "ws_connect_timeout": 12,
            "ws_max_reconnect_failures": 2,
        })
        self.assertEqual(custom.ws_connect_timeout, 12)
        self.assertEqual(custom.ws_max_reconnect_failures, 2)

    def test_load_settings_ignores_invalid_values(self):
        from plugins.platforms.feishu.adapter import FeishuAdapter

        settings = FeishuAdapter._load_settings({
            "ws_connect_timeout": 0,
            "ws_max_reconnect_failures": "bad",
        })
        self.assertEqual(settings.ws_connect_timeout, 30)
        self.assertEqual(settings.ws_max_reconnect_failures, 5)


class TestWSRunnerIntegration(unittest.TestCase):
    def test_stuck_try_connect_is_bounded_and_http_timeout_installed(self):
        from plugins.platforms.feishu import adapter as feishu_adapter

        class _FakeWSClient:
            def __init__(self):
                self._reconnect_nonce = 30
                self._reconnect_interval = 120
                self._ping_interval = 120
                self.attempts = 0

            async def _try_connect(self, cnt):
                self.attempts += 1
                await asyncio.sleep(10)
                return True

            async def _reconnect(self):
                for i in range(3):
                    if await self._try_connect(i):
                        return
                return None

            def start(self):
                loop = sys.modules["lark_oapi.ws.client"].loop
                loop.run_until_complete(self._reconnect())
                raise RuntimeError("stop test client")

        fake_client = _FakeWSClient()
        fake_adapter = SimpleNamespace(
            _ws_thread_loop=None,
            _ws_reconnect_nonce=0,
            _ws_reconnect_interval=1,
            _ws_ping_interval=None,
            _ws_ping_timeout=None,
            _ws_connect_timeout=0.05,
            _ws_max_reconnect_failures=1000,
        )
        original_requests = SimpleNamespace(post=lambda *a, **k: None)
        fake_client_module = ModuleType("lark_oapi.ws.client")
        fake_client_module.loop = SimpleNamespace(name="sdk-default-loop")
        fake_client_module.requests = original_requests
        fake_client_module.websockets = SimpleNamespace(connect=AsyncMock())
        fake_ws_module = ModuleType("lark_oapi.ws")
        fake_ws_module.client = fake_client_module
        fake_root_module = ModuleType("lark_oapi")
        fake_root_module.ws = fake_ws_module

        original_modules = sys.modules.copy()
        original_installed = feishu_adapter._WS_ISOLATION_INSTALLED
        sys.modules["lark_oapi"] = fake_root_module
        sys.modules["lark_oapi.ws"] = fake_ws_module
        sys.modules["lark_oapi.ws.client"] = fake_client_module
        feishu_adapter._WS_ISOLATION_INSTALLED = False
        try:
            started = time.monotonic()
            feishu_adapter._run_official_feishu_ws_client(fake_client, fake_adapter)
            elapsed = time.monotonic() - started
        finally:
            sys.modules.clear()
            sys.modules.update(original_modules)
            feishu_adapter._WS_ISOLATION_INSTALLED = original_installed

        # Three 10s-hanging attempts bounded at 0.05s each.
        self.assertLess(elapsed, 2.0)
        self.assertEqual(fake_client.attempts, 3)
        # Endpoint-discovery POST is now bounded and the loop registration was cleared.
        self.assertIsInstance(fake_client_module.requests, _RequestsProxy)
        self.assertIs(fake_client_module.requests._module, original_requests)
        self.assertIsNone(getattr(feishu_adapter._ws_isolation_state, "loop", None))
        self.assertIsNone(
            getattr(feishu_adapter._ws_isolation_state, "connect_kwargs", None)
        )


if __name__ == "__main__":
    unittest.main()
