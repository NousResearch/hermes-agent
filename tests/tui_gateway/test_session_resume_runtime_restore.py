"""``session.resume`` must rebuild the agent with the STORED session runtime (#103498).

During a disconnect -> reconnect window a stored session (e.g. ``gemini`` + thinking
off) could resume with the profile DEFAULT model/thinking (e.g. ``vision-exp`` + high)
while the persisted row stayed correct. The resumed runtime — not the row — was wrong.

Pinned here, end to end through the real ``session.resume`` RPC against a real store
plus the real deferred agent build (``_start_agent_build``), with a fake ``_make_agent``
that honors the same override/default rule as the real one (an explicit
``reasoning_config_override`` wins, else the ambient default). Two holes, one contract:

* a lazy resume upgraded by the first prompt rebuilt a pure profile-default agent
  (the lazy record carried no overrides at all);
* a stored provider that is no longer routable dropped the WHOLE overrides dict, so
  the stored model/reasoning/tier silently reverted (only the dead provider pin may
  fall back).

The ``follow_profile_config`` case keeps following the profile (the #101514 direction
is explicitly NOT changed by this fix).
"""

from __future__ import annotations

import types

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server

STORED_MODEL = "gemini"
STORED_REASONING_OFF = {"enabled": False}
PROFILE_DEFAULT_MODEL = "vision-exp"
KEY = "20261005_120000_98901a"


def _install(monkeypatch, *, routable):
    """Fake the agent seam + ambient profile defaults; the store is real."""
    events = []

    def fake_make_agent(_sid, _key, **kwargs):
        override = kwargs.get("model_override") or {}
        # Same rule as the real _make_agent: an explicit reasoning override wins,
        # otherwise the agent falls back to the ambient (profile default) config.
        return types.SimpleNamespace(
            model=override.get("model") or PROFILE_DEFAULT_MODEL,
            provider=(override.get("provider") or "vision-provider"),
            reasoning_config=kwargs.get("reasoning_config_override", {"enabled": True, "effort": "high"}),
        )

    for name, value in {
        "_enable_gateway_prompts": lambda: None,
        "_set_session_context": lambda *a, **k: [],
        "_clear_session_context": lambda tokens: None,
        "_make_agent": fake_make_agent,
        "_wire_session_agent": lambda *a: True,
        "_announce_built_agent": lambda *a: None,
        "_emit": lambda *a: events.append(a),
        "_schedule_agent_build": lambda _sid: None,
        "_schedule_resume_hydration": lambda *a, **k: None,
        "_schedule_session_cap_enforcement": lambda: None,
        "_maybe_schedule_auto_continue": lambda *a: None,
        "_child_run_active": lambda _key, _home=None: False,
        "_find_live_session_by_key": lambda _key, _home=None: None,
        "_is_routable_provider": lambda _p: routable,
        # Ambient profile defaults DIFFER from the stored runtime: any leak reads as the default.
        "_config_model_target": lambda: (PROFILE_DEFAULT_MODEL, None),
    }.items():
        monkeypatch.setattr(server, name, value)


def _resume_and_build(monkeypatch, params, model_config, *, routable=True):
    _install(monkeypatch, routable=routable)
    db = open_persistence(profile_scope(home=server.get_hermes_home()))
    try:
        seed_session(db, KEY, "desktop", title="test chat", model=STORED_MODEL,
                     model_config=model_config)
        seed_messages(db, KEY, {"role": "user", "content": "hello"})
    finally:
        db.close()
    before = set(server._sessions)
    try:
        resp = server.handle_request({"id": "1", "method": "session.resume", "params": params})
        assert resp is not None and "result" in resp, resp
        sid = resp["result"]["session_id"]
        session = server._sessions[sid]
        if session.get("resume_history_ready") is not None:
            session["resume_history_ready"].set()  # transcript hydration is stubbed out
        server._start_agent_build(sid, session)
        session["_agent_build_thread"].join(timeout=15)
        assert session.get("agent") is not None, session.get("agent_error")
        return session["agent"]
    finally:
        for live_sid in set(server._sessions) - before:
            server._sessions.pop(live_sid, None)


def _model_config(**extra):
    return {"provider": "gemini", "reasoning_config": dict(STORED_REASONING_OFF), **extra}


@pytest.mark.parametrize(
    ("params", "routable", "config_kwargs"),
    [
        ({"session_id": KEY}, True, {}),
        ({"session_id": KEY, "defer_history": True}, True, {}),
        ({"session_id": KEY, "lazy": True}, True, {}),
        ({"session_id": KEY}, False, {"provider": "removed-provider"}),
    ],
    ids=["cold", "deferred", "lazy-upgrade", "unroutable-provider"],
)
def test_resume_restores_stored_model_and_thinking(monkeypatch, params, routable, config_kwargs):
    agent = _resume_and_build(monkeypatch, params, _model_config(**config_kwargs), routable=routable)
    assert agent.model == STORED_MODEL
    assert agent.reasoning_config == STORED_REASONING_OFF


def test_follow_profile_config_session_still_follows_profile(monkeypatch):
    agent = _resume_and_build(
        monkeypatch, {"session_id": KEY}, _model_config(follow_profile_config=True), routable=True
    )
    assert agent.model == PROFILE_DEFAULT_MODEL
