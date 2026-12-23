"""``/model reset``: a messaging chat's persisted override is cleared, and a local (TUI/Desktop/CLI) session's
owner pin returns to the profile's configured default, without losing the conversation."""

import json
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore, build_session_key
from tests.fixtures.storage_read import session_row

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


def _event(text: str, source: SessionSource) -> MessageEvent:
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source)


@pytest.mark.asyncio
async def test_reset_clears_a_persisted_override_after_restart(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    home = tmp_path / "home"
    home.mkdir()
    # JSON is valid YAML; CI ships no pyyaml for test fixtures.
    (home / "config.yaml").write_text(
        json.dumps({"model": {"default": "cfg-model", "provider": "cfg-prov"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", home)

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", chat_type="dm")
    key = build_session_key(source)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    store.get_or_create_session(source)
    store.set_model_override(key, {"model": "pinned-model", "provider": "pinned-prov"})

    # A fresh runner: the override exists only in the store, as after a gateway restart.
    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(multiplex_profiles=False)
    runner.session_store = store
    runner._session_db = None
    evicted = []
    runner._evict_cached_agent = lambda k, **_kw: evicted.append(k)
    runner._normalize_source_for_session_key = lambda s: s
    runner._session_key_for_source = lambda s: build_session_key(s)
    runner._session_state(key).conversation.one_turn_restore = {"had_override": False, "override": None}

    reply = await runner._handle_model_command(_event("/model reset", source))

    assert "cfg-model" in reply
    assert store.get_model_override(key) is None
    assert runner._session_model_overrides.get(key) is None
    assert runner._session_state(key).conversation.one_turn_restore is None  # an armed --once can't re-plant it
    assert evicted == [key]
    assert "pinned-model" in runner._pending_model_notes[key]

    again = await runner._handle_model_command(_event("/model reset", source))
    assert again != reply and "cfg-model" in again  # nothing left to clear: the "none active" copy
    assert evicted == [key]


def _setup_owner(monkeypatch, model="cfg-a", port=1, key="k", **extra):
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from hermes_constants import get_hermes_home
    from tests.gateway.test_follow_profile_followups import _profile
    from tests.gateway.test_session_follow_profile_config import _owner
    import gateway.run as gateway_run

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    _profile(home, model, port, key, **extra)
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    runner._resolve_session_agent_runtime = (
        lambda **kw: GatewayTurnPrepareMixin._resolve_session_agent_runtime(runner, **kw))
    return home, store, runner, authority, owner


@pytest.mark.asyncio
async def test_owner_reset_returns_a_local_session_to_the_configured_default_read_fresh(monkeypatch):
    """The TUI, Desktop and the attached CLI send ``session.mutate model {model: 'reset'}`` to the owner."""
    from gateway.session_policy import FOLLOW_MODEL_SECTIONS, policy_for_source
    from tests.gateway.test_follow_profile_followups import _profile

    home, store, runner, authority, owner = _setup_owner(monkeypatch, "cfg-a", 1, "k")
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="c", source="tui", cwd=str(home), toolsets=[])})
        sid = created["result"]["session_id"]
        live = authority.sessions[sid]

        async def pick(model):
            snap = session_row(authority.persistence, sid)
            response = await owner.dispatch({"id": model, "method": "session.mutate", "params": dict(
                session_id=sid, request_id=f"{model}-{snap['runtime_revision']}", operation="model",
                payload={"model": model}, expected_revision=snap["runtime_revision"],
                expected_generation=snap["runtime_generation"])})
            return response["result"]

        await pick("other-model")
        assert policy_for_source(runner, live.source).model == "other-model"
        _profile(home, "cfg-b", 1, "k")  # edited after launch: reset reads config.yaml now
        await pick("reset")
        assert policy_for_source(runner, live.source).model == "cfg-b"
        assert policy_for_source(runner, live.source).follows_model_default(authority) is True
        assert policy_for_source(runner, live.source).follows_profile is False
        revision = session_row(authority.persistence, sid)["runtime_revision"]
        again = await pick("reset")
        assert again["status"] == "noop" and "cfg-b" in again["note"]  # nothing to reset, nothing written
        assert session_row(authority.persistence, sid)["runtime_revision"] == revision

        # Once reset, later changes to model.default reach the chat without adopting full profile toolsets.
        _profile(home, "cfg-c", 1, "k")
        assert policy_for_source(runner, live.source).current_model(authority) == "cfg-c"
        assert policy_for_source(runner, live.source).followed_sections == FOLLOW_MODEL_SECTIONS

        # An explicit pick freezes the chat again until another /model reset.
        await pick("cfg-c")
        assert policy_for_source(runner, live.source).follows_model_default(authority) is False
        _profile(home, "cfg-d", 1, "k")
        assert policy_for_source(runner, live.source).current_model(authority) == "cfg-c"

        # Resetting a frozen session that already runs the current default still opts it back into following.
        _profile(home, "cfg-c", 1, "k")
        unfreeze = await pick("reset")
        assert unfreeze.get("status") != "noop"
        assert policy_for_source(runner, live.source).follows_model_default(authority) is True
        _profile(home, "cfg-e", 1, "k")
        assert policy_for_source(runner, live.source).current_model(authority) == "cfg-e"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_model_create_tracks_default_and_reports_live_info(monkeypatch):
    """``session.create(..., follow_model=True)`` tracks ``model.default`` live without adopting
    ``follow_profile_config`` toolsets/MCP, and ``local_session_info`` reports the new default even
    when an idle cached agent was built on the previous default."""
    from gateway.session_contract import SessionRef
    from gateway.session_local import local_session_info
    from gateway.session_policy import FOLLOW_MODEL_SECTIONS, policy_for_source
    from tests.gateway.test_follow_profile_followups import _profile

    home, store, runner, authority, owner = _setup_owner(monkeypatch, "cfg-a", 1, "k")
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="c-follow", source="gui", cwd=str(home), follow_model=True, toolsets=[])})
        sid = created["result"]["session_id"]
        live = authority.sessions[sid]
        policy = policy_for_source(runner, live.source)
        assert policy.follows_model is True
        assert policy.follows_model_default(authority) is True
        assert policy.follows_profile is False
        assert policy.followed_sections == FOLLOW_MODEL_SECTIONS

        ref = SessionRef(authority.profile_id, sid)
        info_a = local_session_info(authority, ref)
        assert info_a["model"] == "cfg-a"
        assert info_a["model_follows_default"] is True

        # Simulate an idle cached agent built on cfg-a, then change model.default to cfg-b.
        stale_agent = SimpleNamespace(model="cfg-a", provider="custom", requested_provider="custom", base_url="", tools=[])
        monkeypatch.setattr(authority, "agent", lambda _ref: stale_agent)
        _profile(home, "cfg-b", 1, "k")
        info_b = local_session_info(authority, ref)
        assert info_b["model"] == "cfg-b"
        assert info_b["model_follows_default"] is True
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_model_explicit_pick_pins_across_default_change_and_restart(monkeypatch):
    """In a default-following chat, picking a model pins it so subsequent ``model.default`` changes
    do not override it on turns before or after a gateway restart."""
    from gateway.session_contract import SessionRef
    from gateway.session_local import local_session_info
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_policy import policy_for_source, policy_scope
    from tests.gateway.test_follow_profile_followups import _profile
    from tests.gateway.test_session_follow_profile_config import _owner, _route

    home, store, runner, authority, owner = _setup_owner(monkeypatch, "model-alpha", 1, "k-pin")
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="fm-pin", source="gui", cwd=str(home), follow_model=True, toolsets=[])})
        sid = created["result"]["session_id"]
        live = authority.sessions[sid]
        ref = SessionRef(authority.profile_id, sid)
        assert _route(runner, live) == ("model-alpha", "http://127.0.0.1:1/v1", "k-pin")
        assert local_session_info(authority, ref)["model_follows_default"] is True

        # Explicitly pick model-beta on the following chat.
        snap = session_row(authority.persistence, sid)
        res = await owner.dispatch({"id": "m", "method": "session.mutate", "params": dict(
            session_id=sid, request_id="pin-beta", operation="model",
            payload={"model": "model-beta"}, expected_revision=snap["runtime_revision"],
            expected_generation=snap["runtime_generation"])})
        assert "result" in res, res

        # Move model.default to model-gamma; a turn must still run the picked model-beta.
        _profile(home, "model-gamma", 1, "k-pin")
        policy = policy_for_source(runner, live.source)
        assert policy.follows_model is False
        assert policy.follows_model_default(authority) is False
        with policy_scope(policy, authority=authority):
            assert _route(runner, live) == ("model-beta", "http://127.0.0.1:1/v1", "k-pin")
        info = local_session_info(authority, ref)
        assert info["model"] == "model-beta"
        assert info["model_follows_default"] is False
    finally:
        await owner.close()
        store.close_all_db_handles()

    # Gateway restart: fresh owner with empty in-memory secrets, plus another model.default change.
    _profile(home, "model-delta", 1, "k-pin")
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        restore_local_session(authority, sid)
        live = authority.sessions[sid]
        ref = SessionRef(authority.profile_id, sid)
        policy = policy_for_source(runner, live.source)
        assert policy.follows_model is False
        assert policy.follows_model_default(authority) is False
        with policy_scope(policy, authority=authority):
            assert _route(runner, live) == ("model-beta", "http://127.0.0.1:1/v1", "k-pin")
        info = local_session_info(authority, ref)
        assert info["model"] == "model-beta"
        assert info["model_follows_default"] is False
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_bot_chat_model_pick_survives_key_rotation_after_restart(monkeypatch):
    """BLOCK 1: Picking a model in a follow_profile_config chat after a key change and restart must succeed."""
    from gateway.session_policy import policy_for_source
    from tests.gateway.test_follow_profile_followups import _profile

    home, store, runner, authority, owner = _setup_owner(monkeypatch, "cfg-a", 1, "k-old")
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="bot-rotate", source="gui", cwd=str(home), follow_profile_config=True, toolsets=[])})
        sid = created["result"]["session_id"]
        live = authority.sessions[sid]

        _profile(home, "cfg-a", 1, "k-new")
        authority._local_config_secrets = {}  # simulate gateway restart

        snap = session_row(authority.persistence, sid)
        res = await owner.dispatch({"id": "m", "method": "session.mutate", "params": dict(
            session_id=sid, request_id="pick-after-rotate", operation="model",
            payload={"model": "picked-model"}, expected_revision=snap["runtime_revision"],
            expected_generation=snap["runtime_generation"])})
        assert "result" in res, res
        assert policy_for_source(runner, live.source).model == "picked-model"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_model_pick_reasoning_and_managed_worker_survive_key_rotation_after_restart(monkeypatch):
    """BLOCK 2: follow_model chats must allow model picks, /reasoning, and managed-worker secret recovery after key change + restart."""
    from gateway.session_policy import policy_for_source
    from gateway.session_policy_credentials import recover_config_secrets
    from tests.gateway.test_follow_profile_followups import _profile

    home, store, runner, authority, owner = _setup_owner(monkeypatch, "cfg-a", 1, "k-old")
    runner._set_session_reasoning_override = lambda *a, **kw: None
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="fm-rotate", source="gui", cwd=str(home), follow_model=True, toolsets=[])})
        sid = created["result"]["session_id"]
        live = authority.sessions[sid]

        _profile(home, "cfg-a", 1, "k-new")
        authority._local_config_secrets = {}  # simulate gateway restart

        # Managed-worker _bootstrap calls recover_config_secrets(authority, policy) with default skip=None.
        policy = policy_for_source(runner, live.source)
        recovered = recover_config_secrets(authority, policy)
        assert ("model", "api_key") not in recovered

        # /reasoning mutation calls _rebind -> recover_config_secrets(authority, old) with default skip=None.
        snap = session_row(authority.persistence, sid)
        r_res = await owner.dispatch({"id": "r", "method": "session.mutate", "params": dict(
            session_id=sid, request_id="reasoning-after-rotate", operation="reasoning",
            payload={"effort": "high"}, expected_revision=snap["runtime_revision"],
            expected_generation=snap["runtime_generation"])})
        assert "result" in r_res, r_res

        # Explicit model pick on a fresh restart of a follow_model chat must also succeed.
        authority._local_config_secrets = {}
        snap = session_row(authority.persistence, sid)
        m_res = await owner.dispatch({"id": "m", "method": "session.mutate", "params": dict(
            session_id=sid, request_id="pick-after-rotate", operation="model",
            payload={"model": "picked-model"}, expected_revision=snap["runtime_revision"],
            expected_generation=snap["runtime_generation"])})
        assert "result" in m_res, m_res
        pinned = policy_for_source(runner, live.source)
        assert pinned.model == "picked-model"
        assert pinned.follows_model is False
        assert pinned.config(authority)["model"]["api_key"] == "k-new"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_local_session_info_keeps_active_fallback_model_for_following_chats(monkeypatch):
    """BLOCK 3: A default-following chat (follow_model or follow_profile_config) running on a fallback must report the fallback model."""
    from gateway.session_contract import SessionRef
    from gateway.session_local import local_session_info
    from tests.gateway.test_follow_profile_followups import _profile

    home, store, _runner, authority, owner = _setup_owner(monkeypatch, "primary", 1, "k")
    try:
        for req_id, flag in (("fm-fb", {"follow_model": True}), ("bot-fb", {"follow_profile_config": True})):
            created = await owner.dispatch({"id": req_id, "method": "session.create", "params": dict(
                request_id=req_id, source="gui", cwd=str(home), toolsets=[], **flag)})
            sid = created["result"]["session_id"]
            ref = SessionRef(authority.profile_id, sid)
            fallback_agent = SimpleNamespace(
                model="fallback-model",
                provider="openrouter",
                requested_provider="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_mode="chat_completions",
                tools=[],
                _fallback_activated=True,
                _provider_fallback_active=True,
                _primary_runtime={"model": "primary", "provider": "custom"},
            )
            monkeypatch.setattr(authority, "agent", lambda _ref, a=fallback_agent: a)
            info = local_session_info(authority, ref)
            assert info["model"] == "fallback-model", (req_id, info)
            assert info["provider"] == "openrouter", (req_id, info)

            # Once the profile default actually moves away from primary, idle info reports the new default.
            _profile(home, "new-default", 2, "k")
            info_moved = local_session_info(authority, ref)
            assert info_moved["model"] == "new-default", (req_id, info_moved)
            _profile(home, "primary", 1, "k")
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_follow_model_reasoning_overrides_match_between_turn_and_session_info(monkeypatch):
    """RISK 1: Moving model.default must resolve the new model's reasoning_overrides on turns, matching session.info."""
    from gateway.session_contract import SessionRef
    from gateway.session_local import local_session_info
    from gateway.session_policy import policy_for_source
    from tests.gateway.test_follow_profile_followups import _profile

    overrides = {"agent": {"reasoning_overrides": {"model-a": "low", "model-b": "high"}}}
    home, store, runner, authority, owner = _setup_owner(monkeypatch, "model-a", 1, "k", **overrides)
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="fm-reason", source="gui", cwd=str(home), follow_model=True, toolsets=[])})
        sid = created["result"]["session_id"]
        live = authority.sessions[sid]
        ref = SessionRef(authority.profile_id, sid)

        _profile(home, "model-b", 1, "k", **overrides)
        info = local_session_info(authority, ref)
        turn_reasoning = policy_for_source(runner, live.source).current_reasoning_config(runner, live.route)
        assert info["reasoning_effort"] == "high"
        assert turn_reasoning == {"enabled": True, "effort": "high"}
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_stale_cached_agent_effort_fields_use_new_provider_not_old_agent(monkeypatch):
    """RISK 2: For a stale idle cached agent, local_session_info must resolve effort/speed with the new provider, not the old agent."""
    from gateway import session_local
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from gateway.session_contract import SessionRef
    from hermes_constants import get_hermes_home
    from tests.gateway.test_session_follow_profile_config import _owner
    import gateway.run as gateway_run

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    (home / "config.yaml").write_text(
        json.dumps({
            "model": {"provider": "old-provider", "default": "model-a"},
            "agent": {"reasoning_overrides": {"model-a": "low", "model-b": "high"}},
        }),
        encoding="utf-8",
    )
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    runner._resolve_session_agent_runtime = (
        lambda **kw: GatewayTurnPrepareMixin._resolve_session_agent_runtime(runner, **kw))
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": dict(
            request_id="fm-effort-prov", source="gui", cwd=str(home), follow_model=True, toolsets=[])})
        sid = created["result"]["session_id"]
        ref = SessionRef(authority.profile_id, sid)
        stale_agent = SimpleNamespace(
            model="model-a",
            provider="old-provider",
            requested_provider="old-provider",
            base_url="http://127.0.0.1:1/v1",
            api_mode="chat_completions",
            reasoning_config={"enabled": True, "effort": "low"},
            service_tier="",
            tools=[],
        )
        monkeypatch.setattr(authority, "agent", lambda _ref: stale_agent)
        (home / "config.yaml").write_text(
            json.dumps({
                "model": {"provider": "new-provider", "default": "model-b"},
                "agent": {"reasoning_overrides": {"model-a": "low", "model-b": "high"}},
            }),
            encoding="utf-8",
        )

        seen = []
        real_effort_fields = session_local.effort_fields
        def spy_effort_fields(config, tier, model, provider, base_url, api_mode=None):
            seen.append((model, provider, config))
            return real_effort_fields(config, tier, model, provider, base_url, api_mode)
        monkeypatch.setattr(session_local, "effort_fields", spy_effort_fields)

        info = session_local.local_session_info(authority, ref)
        assert seen == [("model-b", "new-provider", {"enabled": True, "effort": "high"})]
        assert info["provider"] == "new-provider"
        assert info["reasoning_effort"] == "high"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_picked_chat_turn_uses_current_profile_fallback_after_edit(monkeypatch):
    """A picked chat whose main model fails runs the CURRENT profile fallback chain after a
    ``fallback_providers`` edit (re-read per turn by ``TurnRunner``)."""
    import threading
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_policy import policy_for_source, policy_scope
    from gateway.turn_context import TurnContext
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text

    with (
        FakeLLMServer(lambda _req: Error(status=503, message="primary down")) as primary,
        FakeLLMServer([Text("old fallback")]) as fb_old_srv,
        FakeLLMServer([Text("new fallback")]) as fb_new_srv,
    ):
        fb_old = [{"provider": "custom", "model": "fb-old", "base_url": fb_old_srv.base_url, "api_key": "k-old"}]
        fb_new = [{"provider": "custom", "model": "fb-new", "base_url": fb_new_srv.base_url, "api_key": "k-new"}]

        def write_cfg(fallbacks):
            (home / "config.yaml").write_text(
                json.dumps({
                    "model": {
                        "provider": "custom",
                        "base_url": primary.base_url,
                        "default": "model-alpha",
                        "api_key": "k-main",
                    },
                    "agent": {"api_max_retries": 0},
                    "fallback_providers": fallbacks,
                }),
                encoding="utf-8",
            )

        home, store, runner, authority, owner = _setup_owner(monkeypatch, "model-alpha", 1, "k-main")
        write_cfg(fb_old)
        try:
            created = await owner.dispatch({"id": "c1", "method": "session.create", "params": dict(
                request_id="picked-fb-turn", source="gui", cwd=str(home), toolsets=[])})
            sid = created["result"]["session_id"]
            live = authority.sessions[sid]

            snap = session_row(authority.persistence, sid)
            picked = await owner.dispatch({"id": "m1", "method": "session.mutate", "params": dict(
                session_id=sid, request_id="pick-beta", operation="model",
                payload={"model": "model-beta"}, expected_revision=snap["runtime_revision"],
                expected_generation=snap["runtime_generation"])})
            assert "result" in picked, picked

            # Edit fallback_providers after the model was picked.
            write_cfg(fb_new)

            runner.config = GatewayConfig()
            runner._provider_routing = {}
            runner._agent_cache_lock = threading.Lock()
            runner._agent_cache = {}
            runner.persistence = authority.persistence
            runner._prefill_messages = None
            runner._pending_model_notes = {}
            runner._pending_skills_reload_notes = {}
            runner._pre_agent_fallback_notice = None
            runner._get_system_prompt_for_channel = lambda *_a, **_kw: None
            runner._resolve_session_reasoning_config = lambda *_a, **_kw: None
            runner._resolve_session_service_tier = lambda *_a, **_kw: None
            runner._resolve_turn_agent_config = lambda _msg, model, rt, **_kw: {
                "model": model, "runtime": {k: v for k, v in rt.items() if k != "request_overrides"}}
            runner._agent_config_signature = lambda *_a, **_kw: ("sig",)
            runner._extract_cache_busting_config = GatewayRunner._extract_cache_busting_config
            runner._refresh_fallback_model = GatewayRunner._refresh_fallback_model.__get__(runner)
            runner._apply_fallback_chain_to_agent = GatewayRunner._apply_fallback_chain_to_agent
            runner._enforce_agent_cache_cap = lambda: None
            runner._idle_compact_after_for_source = lambda *_a, **_kw: 0
            runner._consume_pending_native_image_paths = lambda *_a, **_kw: []
            runner._consume_pending_turn_sidecar_notes = lambda *_a, **_kw: []
            runner._reply_will_be_spoken = lambda *_a, **_kw: False
            runner._sync_session_model_from_agent = lambda *_a, **_kw: None
            runner._is_telegram_topic_lane = lambda *_a, **_kw: False
            runner._is_discord_auto_thread_lane = lambda *_a, **_kw: False
            runner._is_relay_discord_channel_lane = lambda *_a, **_kw: False

            policy = policy_for_source(runner, live.source)
            ctx = TurnContext(
                source=live.source,
                message="hello",
                history=[],
                session_id=sid,
                session_key=live.route,
                user_config=policy.config(authority),
                inbound_message_id="adm-fb-1",
                AIAgent=AIAgent,
                resolve_display_setting=lambda *_a: False,
                _run_still_current=lambda: True,
                _hooks_ref=SimpleNamespace(loaded_hooks=False),
            )
            with policy_scope(policy, authority=authority):
                result = TurnRunner(runner, ctx).run_sync()

            assert result["final_response"] == "new fallback"
            assert primary.main_requests()
            assert {r["model"] for r in primary.main_requests()} == {"model-beta"}
            assert fb_old_srv.requests == []
            assert [r["model"] for r in fb_new_srv.main_requests()] == ["fb-new"]
        finally:
            await owner.close()
            store.close_all_db_handles()
