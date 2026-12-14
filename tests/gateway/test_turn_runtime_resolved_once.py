"""A gateway turn resolves its model/credential runtime once, and never on the event loop.

Before: the hygiene pre-check resolved it synchronously on the event loop (an auth-store lock and,
for Nous, a new TLS client: every other session's frames waited), and the turn's worker resolved it
again moments later. The reuse must never outlive a route switch: a session that moved to another
provider between the check and the worker must run on the new provider's credentials.
"""
import asyncio
import contextvars
import threading
from types import SimpleNamespace

from gateway.run import GatewayRunner
from gateway.run_turn_hygiene import GatewayTurnHygieneMixin


def test_hygiene_resolves_off_the_loop_and_the_turn_worker_reuses_it_until_the_route_moves(monkeypatch):
    import gateway.run as gateway_run

    config = {"model": {"provider": "custom", "default": "m", "base_url": "http://127.0.0.1:9/v1"}}
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)
    calls: list[bool] = []
    session = SimpleNamespace(conversation=SimpleNamespace(model_override=None))

    def resolve(*, source, session_key, user_config=None, **_kw):
        try:
            asyncio.get_running_loop()
            calls.append(True)  # called on the event loop thread
        except RuntimeError:
            calls.append(False)
        override = session.conversation.model_override
        if override:
            return override["model"], {"provider": override["provider"], "base_url": "http://127.0.0.1:8/v1",
                                       "api_key": "new-provider-key"}
        return "m", {"provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"}

    class _Runner(GatewayTurnHygieneMixin):
        _HygieneSettings = GatewayRunner._HygieneSettings
        _resolve_session_agent_runtime = staticmethod(resolve)

        def _resolve_session_key_or_none(self, _source, session_key):
            return session_key

        def _peek_session_state(self, _key):
            return session

    runner = _Runner()
    source = SimpleNamespace(platform=None, chat_id="c")

    async def turn(between=lambda: None):
        hs = await runner._hmwa_hygiene_settings(source, "sk")
        assert (hs.api_key, hs.base_url) == ("k", "http://127.0.0.1:9/v1")
        between()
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

    # The session switches provider after the check: the worker must not run on the old credentials.
    calls.clear()
    model, runtime = asyncio.run(turn(lambda: setattr(
        session.conversation, "model_override", {"provider": "local-test", "model": "local-model"})))
    assert calls == [False, False], f"resolutions (True = on the event loop): {calls}"
    assert (model, runtime["api_key"]) == ("local-model", "new-provider-key")
