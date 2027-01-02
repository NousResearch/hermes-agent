"""Canonical origin and continuation checks for gateway resume handles."""

import dataclasses
from unittest.mock import MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, build_session_key
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_resume_command import _make_runner


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        yield db


def origin(platform=Platform.TELEGRAM, **kw):
    return SessionSource(platform=platform, chat_id="123", user_id="123", **kw)


def seed_origin(db, sid, source, **kw):
    fields = dict(user_id=source.user_id, chat_id=source.chat_id, chat_type=source.chat_type,
                  thread_id=source.thread_id, session_key=build_session_key(source), origin=source.to_dict())
    fields.update(kw)
    seed_session(db, sid, source.platform.value, **fields)


def runner_for(db, source, *, admin=False):
    runner = _make_runner(db, event=MessageEvent(text="/resume", source=source))
    runner.config.multiplex_profiles = False
    if admin:
        runner.config.platforms = {source.platform: PlatformConfig(
            extra={"allow_admin_from": [source.user_id], "group_allow_admin_from": [source.user_id]})}
    runner._release_running_agent_state = MagicMock()
    runner._clear_conversation_scope = MagicMock()
    runner._evict_cached_agent = MagicMock()
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_root", [False, True])
@pytest.mark.parametrize("handle", ["root", "Work", "1"])
async def test_resume_checks_both_root_and_tip_before_mutation(store, foreign_root, handle):
    caller = origin()
    foreign = dataclasses.replace(caller, chat_id="999", user_id="999")
    seed_origin(store, "root", foreign if foreign_root else caller, title="Work", end_reason="compression")
    seed_origin(store, "tip", caller if foreign_root else foreign, parent_session_id="root", title="Work #2")
    runner = runner_for(store, caller)
    await runner._handle_resume_command(MessageEvent(text=f"/resume {handle}", source=caller))
    runner.session_store.switch_session.assert_not_called()
    runner._release_running_agent_state.assert_not_called()
    runner._clear_conversation_scope.assert_not_called()
    runner._evict_cached_agent.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", [Platform.TELEGRAM, Platform.MATRIX])
@pytest.mark.parametrize("flag,admin,allowed", [("", False, False), ("--cross-room", False, False),
                                                ("--cross-room", True, True), ("--all", True, True)])
async def test_override_requires_admin_and_stays_in_platform(store, platform, flag, admin, allowed):
    caller = origin(platform)
    foreign = dataclasses.replace(caller, chat_id="999", user_id="999")
    seed_origin(store, "target", foreign, title="Target")
    runner = runner_for(store, caller, admin=admin)
    await runner._handle_resume_command(MessageEvent(text=f"/resume {flag} target", source=caller))
    expected = allowed and (flag != "--cross-room" or platform == Platform.MATRIX)
    assert runner.session_store.switch_session.called is expected
    # Even configured administrators cannot resume a different platform by id or title.
    seed_origin(store, "other-platform", origin(Platform.DISCORD), title="Other")
    runner.session_store.switch_session.reset_mock()
    for handle in ("other-platform", "Other"):
        await runner._handle_resume_command(MessageEvent(text=f"/resume {flag} {handle}", source=caller))
        runner.session_store.switch_session.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", [Platform.TELEGRAM, Platform.MATRIX])
async def test_foreign_and_missing_reply_identically(store, platform):
    caller = origin(platform)
    runner = runner_for(store, caller)
    event = MessageEvent(text="/resume target", source=caller)
    missing = await runner._handle_resume_command(event)
    seed_origin(store, "target", dataclasses.replace(caller, chat_id="999", user_id="999"))
    assert await runner._handle_resume_command(event) == missing


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("chat_id", "999"), ("user_id", "999"),
                                         ("session_key", "agent:main:telegram:dm:999"),
                                         ("chat_type", "group"), ("thread_id", "other")])
async def test_persisted_origin_must_agree_with_dedicated_columns(store, field, value):
    caller = origin()
    seed_origin(store, "target", caller)
    raw_holder(store)._conn.execute(f"UPDATE sessions SET {field} = ? WHERE id = 'target'", (value,))
    raw_holder(store)._conn.commit()
    assert not await runner_for(store, caller)._resume_target_allowed(caller, "target")


@pytest.mark.asyncio
async def test_historical_matrix_origin_and_dm_identity_transition(store):
    matrix = origin(Platform.MATRIX, chat_type="group")
    seed_origin(store, "matrix", matrix)
    assert await runner_for(store, matrix)._resume_target_allowed(matrix, "matrix")
    old = origin(Platform.SIGNAL)
    seed_origin(store, "dm", old)
    caller = dataclasses.replace(old, user_id="new-namespace", user_id_alt="open-id")
    assert await runner_for(store, caller)._resume_target_allowed(caller, "dm")
    assert not await runner_for(store, caller)._resume_target_allowed(
        dataclasses.replace(caller, chat_id="999"), "dm")


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_title_candidates_skip_foreign_and_archive_names(store, admin):
    caller = origin()
    seed_origin(store, "exact", caller, title="Work")
    seed_origin(store, "owned", caller, title="Work #2")
    seed_origin(store, "foreign", dataclasses.replace(caller, chat_id="999"), title="Work #3")
    seed_origin(store, "archive", caller, title="Work #archive")
    runner = runner_for(store, caller, admin=admin)
    await runner._handle_resume_command(MessageEvent(text="/resume --all Work", source=caller))
    assert runner.session_store.switch_session.call_args.args[1] == "owned"


@pytest.mark.asyncio
async def test_live_origin_keeps_priority_and_shared_thread_policy(store):
    # Matrix checks its last durable lane even when an older live route survives a move.
    caller = origin(Platform.DISCORD, chat_type="group", thread_id="thread")
    seed_origin(store, "target", dataclasses.replace(caller, chat_id="999"))
    runner = runner_for(store, caller)
    runner._gateway_session_origin_for_id = lambda _sid: dataclasses.replace(caller, user_id="peer")
    assert await runner._resume_target_allowed(caller, "target")
    runner._gateway_session_origin_for_id = lambda _sid: dataclasses.replace(caller, thread_id="foreign")
    assert not await runner._resume_target_allowed(caller, "target")


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["", "{", "{}", "[]", '{"platform":"telegram"}',
                                      '{"platform":"telegram","chat_type":"dm","chat_id":123}',
                                      '{"platform":"telegram","chat_type":"dm","chat_id":"123",'
                                      '"user_id":"123","thread_id":null,"shared_session":"false"}'])
async def test_nonnull_bad_origins_never_fall_back_to_legacy(store, payload):
    caller = origin()
    seed_origin(store, "target", caller)
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET origin_json = ? WHERE id = 'target'", (payload,)))
    assert not await runner_for(store, caller)._resume_target_allowed(caller, "target")


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [False, True])
async def test_shared_caller_retains_participantless_group_origin(store, live):
    caller = origin(chat_type="group", shared_session=True)
    shared = dataclasses.replace(caller, user_id=None, shared_session=False)
    seed_origin(store, "target", shared)
    runner = runner_for(store, caller)
    if live:
        runner._gateway_session_origin_for_id = lambda _sid: shared
    assert await runner._resume_target_allowed(caller, "target")


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_matrix_list_and_resume_follow_the_stored_lane(store, stale):
    caller = origin(Platform.MATRIX, chat_type="group")
    lane = dataclasses.replace(caller, chat_id="elsewhere") if stale else caller
    seed_origin(store, "saved", lane, title="Plan")
    runner = runner_for(store, caller)
    if stale:
        runner._gateway_session_origin_for_id = lambda _sid: caller
    assert await runner._resume_row_visible(caller, {"id": "saved"}, False) is not stale
    reply = await runner._handle_resume_command(MessageEvent(text="/resume --cross-room Plan", source=caller))
    assert runner.session_store.switch_session.called is not stale
    assert "Cross-room resume" not in reply


@pytest.mark.asyncio
async def test_matrix_cross_room_must_authorize_each_segment(store):
    caller = origin(Platform.MATRIX, chat_type="group")
    seed_origin(store, "root", dataclasses.replace(caller, user_id="other"), end_reason="compression")
    seed_origin(store, "tip", caller, parent_session_id="root", title="Plan")
    runner = runner_for(store, caller)
    await runner._handle_resume_command(MessageEvent(text="/resume --cross-room Plan", source=caller))
    runner.session_store.get_or_create_session.assert_not_called()
    runner.session_store.switch_session.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("platform,restored", [(Platform.TELEGRAM, False), (Platform.TELEGRAM, True),
                                               (Platform.MATRIX, False)])
async def test_named_standalone_can_reopen_its_own_unstamped_origin(tmp_path, monkeypatch, platform, restored):
    from gateway.session import SessionStore
    from gateway.session_identity import resolve_identity

    home = tmp_path / "profiles" / "work"
    home.mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: home)
    with open_persistence(profile_scope(home=home)) as db:
        caller = origin(platform)
        runner = runner_for(db, caller)
        runner._primary_profile_name = "work"
        identity = resolve_identity(caller, runner=runner)
        assert db.sessions.store_owner() == identity.runtime_profile == "work"
        key = runner._session_key_for_source(caller)
        seed_session(db, title="Saved", **SessionStore._session_create_kwargs(
            session_id="saved", session_key=key, origin=caller, source_value=platform.value,
            display_name=None, parent_session_id=None))
        saved = db.sessions.get("saved")
        assert saved.profile_name == "work" and "profile" not in saved.origin
        live = SessionSource.from_dict(saved.origin)
        if restored:
            runner._gateway_session_origin_for_id = MagicMock(return_value=live)
        reply = await runner._handle_resume_command(MessageEvent(text="/resume", source=caller))
        assert "Saved" in reply
        assert db.sessions.get("saved") == saved and caller.profile is live.profile is None
        await runner._handle_resume_command(MessageEvent(text="/resume saved", source=caller))
        switch = runner.session_store.switch_session
        assert isinstance(switch, MagicMock)
        switch.assert_called_once_with(key, "saved", preserve_prompt_pin=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["default-store", "foreign-store", "unknown-store", "multiplex", "foreign-row",
                                  "default-origin", "foreign-origin", "transport", "key", "foreign-live",
                                  "foreign-live-matrix"])
async def test_unstamped_profile_inference_requires_independent_standalone_proof(tmp_path, monkeypatch, case):
    from gateway.session_identity import resolve_identity

    home = tmp_path / "profiles" / "work"
    location = {"default-store": tmp_path, "foreign-store": tmp_path / "profiles" / "other",
                "unknown-store": tmp_path / "unknown"}.get(case, home)
    location.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: home)
    with open_persistence(profile_scope(home=location)) as db:
        platform = Platform.MATRIX if case == "foreign-live-matrix" else Platform.TELEGRAM
        caller = origin(platform)
        runner = runner_for(db, caller)
        runner._primary_profile_name = "work"
        runner.config.multiplex_profiles = case == "multiplex"
        if case == "multiplex":
            caller.profile = "work"
        resolve_identity(caller, runner=runner, primary_home=home)
        historical = origin(platform, profile={"default-origin": "default", "foreign-origin": "other"}.get(case))
        seed_origin(db, "saved", historical, profile_name="other" if case == "foreign-row" else "work",
                    transport_profile="bridge" if case == "transport" else None,
                    session_key="wrong-key" if case == "key" else runner._session_key_for_source(caller))
        if case in ("foreign-live", "foreign-live-matrix"):
            runner._gateway_session_origin_for_id = MagicMock(return_value=origin(platform, profile="other"))
        assert not await runner._resume_target_allowed(caller, "saved")


@pytest.mark.asyncio
async def test_resume_uses_pinned_profile_identity_after_topic_normalization(store, tmp_path):
    from gateway.session_identity import RoutingIdentity, identity_of

    caller = origin(profile="stale-route")
    identity = RoutingIdentity(transport_profile="bridge", runtime_profile="work",
                               authorization_home=tmp_path / "bridge", runtime_home=tmp_path / "work",
                               multiplexed=True, transport=None)
    caller._identity = identity
    historical = dataclasses.replace(caller, profile="work", thread_id="topic")
    seed_origin(store, "target", historical, profile_name="work",
                session_key=build_session_key(historical, profile="work"))
    runner = runner_for(store, caller)
    runner.config.multiplex_profiles = True
    runner._normalize_source_for_session_key = lambda src: dataclasses.replace(src, thread_id="topic")
    runner._resolve_profile_for_source = MagicMock(side_effect=AssertionError("must not re-route"))
    from gateway.session_resume_origin import normalized_resume_source
    normalized = normalized_resume_source(runner, caller)
    record = store.sessions.get("target")
    assert record.profile_name == "work"
    assert record.session_key == runner._session_key_for_source(normalized)
    assert runner._persisted_row_proves_owner(normalized, record.as_session_row())
    reply = await runner._handle_resume_command(MessageEvent(text="/resume target", source=caller))
    assert runner.session_store.switch_session.called, (reply, store.sessions.get("target"))
    runner.session_store.switch_session.assert_called_once()
    assert runner.session_store.switch_session.call_args.args[0] == build_session_key(historical, profile="work")
    assert identity_of(caller) is identity
    assert caller.thread_id is None
    runner._resolve_profile_for_source.assert_not_called()
