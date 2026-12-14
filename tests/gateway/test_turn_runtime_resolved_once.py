"""A gateway turn resolves its model/credential runtime once, and never on the event loop.

Before: the hygiene pre-check resolved it synchronously on the event loop (an auth-store lock and,
for Nous, a new TLS client: every other session's frames waited), and the turn's worker resolved it
again moments later. The reuse is the turn's alone: exactly one worker takes it, and a session that
moved to another provider between the check and the worker runs on the new provider's credentials.
"""
import asyncio
import contextvars
import threading
from types import SimpleNamespace

from gateway.run import GatewayRunner
from gateway.run_turn_hygiene import GatewayTurnHygieneMixin


def test_hygiene_resolves_off_the_loop_and_exactly_one_worker_reuses_it_until_the_route_moves(monkeypatch):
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

    def worker(ctx):
        """The turn's worker: a copy of the turn's context, on another thread, as run_sync runs."""
        out = {}

        def run():
            try:
                from gateway.turn_runtime_memo import resolve_turn_runtime
            except ImportError:  # base: run_sync resolved afresh; let the call count be what fails
                def resolve_turn_runtime(r, *, source, session_key, user_config):
                    return r._resolve_session_agent_runtime(source=source, session_key=session_key,
                                                            user_config=user_config)
            import inspect
            turn_kw = {"turn": 7} if "turn" in inspect.signature(resolve_turn_runtime).parameters else {}
            out["r"] = ctx.copy().run(resolve_turn_runtime, runner, source=source, session_key="sk",
                                      user_config=config, **turn_kw)
        t = threading.Thread(target=run)
        t.start()
        t.join()
        return out["r"]

    async def turn(between=lambda: None):
        import inspect
        turn_arg = (7,) if "run_generation" in inspect.signature(runner._hmwa_hygiene_settings).parameters else ()
        hs = await runner._hmwa_hygiene_settings(source, "sk", *turn_arg)  # older heads: no turn identity
        assert (hs.api_key, hs.base_url) == ("k", "http://127.0.0.1:9/v1")
        between()
        return contextvars.copy_context()

    ctx = asyncio.run(turn())
    model, runtime = worker(ctx)
    assert calls == [False], f"resolutions (True = on the event loop): {calls}"
    assert (model, runtime["api_key"]) == ("m", "k")
    # A second worker dispatched from the same turn context (a queued follow-up) resolves afresh.
    worker(ctx)
    assert calls == [False, False], "the parked resolution was handed to a second worker"

    # A hosted-room member: the check runs outside the room's policy scope (frozen route), the worker
    # inside it (the member profile's live route), so the worker always resolves for itself.
    import gateway.session_authorities as authorities
    from gateway import session_policy
    room = SimpleNamespace(source="bot_room", effective=lambda *_a, **_k: (config, "m"))
    monkeypatch.setattr(session_policy, "policy_for_source", lambda *_a: room)
    monkeypatch.setattr(authorities, "active_authority", lambda *_a: None)
    calls.clear()
    worker(asyncio.run(turn()))
    assert calls == [False, False], f"a room turn reused the check's out-of-scope resolution: {calls}"
    monkeypatch.undo()
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)

    # The session switches provider after the check: the worker must not run on the old credentials.
    calls.clear()
    ctx = asyncio.run(turn(lambda: setattr(
        session.conversation, "model_override", {"provider": "local-test", "model": "local-model"})))
    model, runtime = worker(ctx)
    assert calls == [False, False], f"resolutions (True = on the event loop): {calls}"
    assert (model, runtime["api_key"]) == ("local-model", "new-provider-key")
