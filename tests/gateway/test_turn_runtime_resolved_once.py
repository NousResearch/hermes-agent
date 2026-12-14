"""A gateway turn resolves its model/credential runtime once, and never on the event loop.

Before: the hygiene pre-check resolved it synchronously on the event loop (an auth-store lock and,
for Nous, a new TLS client: every other session's frames waited), and the turn's worker resolved it
again moments later.
"""
import asyncio
import contextvars
import threading
from types import SimpleNamespace

from gateway.run import GatewayRunner
from gateway.run_turn_hygiene import GatewayTurnHygieneMixin


def test_hygiene_resolves_off_the_loop_and_the_turn_worker_reuses_it(monkeypatch):
    import gateway.run as gateway_run

    config = {"model": {"provider": "custom", "default": "m", "base_url": "http://127.0.0.1:9/v1"}}
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)
    calls: list[bool] = []

    def resolve(*, source, session_key, user_config=None, **_kw):
        try:
            asyncio.get_running_loop()
            calls.append(True)  # called on the event loop thread
        except RuntimeError:
            calls.append(False)
        return "m", {"provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"}

    class _Runner(GatewayTurnHygieneMixin):
        _HygieneSettings = GatewayRunner._HygieneSettings
        _resolve_session_agent_runtime = staticmethod(resolve)

    runner = _Runner()
    source = SimpleNamespace(platform=None, chat_id="c")

    async def turn():
        hs = await runner._hmwa_hygiene_settings(source, "sk")
        assert (hs.api_key, hs.base_url) == ("k", "http://127.0.0.1:9/v1")
        # The worker runs in a copy of the turn's context, on another thread, as run_sync does.
        out = {}
        ctx = contextvars.copy_context()

        def worker():
            try:
                from gateway.run_turn_prepare import resolve_turn_runtime
            except ImportError:  # base: run_sync resolved afresh; let the call count be what fails
                def resolve_turn_runtime(r, **kw):
                    return r._resolve_session_agent_runtime(**kw)
            out["r"] = ctx.run(resolve_turn_runtime, runner, source=source, session_key="sk", user_config=config)
        t = threading.Thread(target=worker)
        t.start()
        t.join()
        return out["r"]

    model, runtime = asyncio.run(turn())

    assert calls == [False], f"resolutions (True = on the event loop): {calls}"
    assert (model, runtime["api_key"]) == ("m", "k")
