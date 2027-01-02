"""``/agents`` shows the caller's own session; ``--all`` widens it for a configured admin only.

The real handler reads the real process registry and the real delegation registry, and the admin
check is the real slash-access policy of the caller's platform.
"""

import asyncio
import gc
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from agent.subagents import background as delegations
from gateway import agents_listing
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, SessionStore, build_session_key
from gateway.session_identity import RoutingIdentity
from hermes_cli import anon_auth
from terminal_backends.process_registry import ProcessSession, process_registry
from tests.gateway.test_detached_conversation_lifecycle import _moved_on

_ADMIN, _MEMBER = "111", "222"


def _source(user, platform=Platform.TELEGRAM, chat_type="dm", chat_id=None):
    return SessionSource(platform=platform, user_id=user, chat_id=chat_id or user, chat_type=chat_type)


_OTHERS = {
    "member": _source(_MEMBER),
    "matrix": _source("@bob:example.org", Platform.MATRIX, "group", "!room:example.org"),
}


@pytest.fixture
def busy_runner(monkeypatch):
    """A gateway where the admin's DM, the member's DM and a Matrix room each run an agent, a
    background process and a background delegation, plus one ownerless async job."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="tok-TEST")})
    delegations._reset_for_tests()
    gate = threading.Event()
    keys = {name: build_session_key(src) for name, src in {"admin": _source(_ADMIN), **_OTHERS}.items()}
    runner._running_agents = {
        key: SimpleNamespace(session_id=f"sid-{name}", model="m") for name, key in keys.items()}
    monkeypatch.setattr(process_registry, "_running", {
        f"proc-{name}": ProcessSession(id=f"proc-{name}", command=f"sleep {name}", session_key=key,
                                       started_at=time.time())
        for name, key in keys.items()})
    monkeypatch.setattr(process_registry, "_refresh_detached_session", lambda session: session)
    monkeypatch.setattr(process_registry, "_reconcile_local_exit", lambda session: None)
    for name, key in keys.items():
        result = delegations.dispatch_async_delegation(
            goal=f"goal-{name}", context=None, toolsets=None, role="leaf", model="m", session_key=key,
            max_async_children=5, runner=lambda: gate.wait(30) and {})
        assert result["status"] == "dispatched"
    runner._background_tasks = [SimpleNamespace(done=lambda: False)]
    yield runner
    gate.set()
    deadline = time.monotonic() + 5
    while delegations.active_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    delegations._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


def _set_admins(runner, admins):
    runner.config.platforms[Platform.TELEGRAM].extra = {"allow_admin_from": admins} if admins else {}


def _shown(text, name):
    return [marker for marker in (f"sid-{name}", f"proc-{name}", f"goal-{name}") if marker in text]


@pytest.mark.asyncio
@pytest.mark.parametrize("admins,command,user", [
    ([], "/agents", _ADMIN), ([], "/agents --all", _ADMIN),
    ([_ADMIN], "/agents", _ADMIN), ([_ADMIN], "/agents --all", _MEMBER),
], ids=["no-admin-list", "no-admin-list-all", "admin-without-all", "member-all"])
async def test_agents_shows_only_the_callers_session(busy_runner, admins, command, user):
    _set_admins(busy_runner, admins)
    text = await busy_runner._handle_agents_command(MessageEvent(text=command, source=_source(user)))

    own, other = ("admin", "member") if user == _ADMIN else ("member", "admin")
    assert len(_shown(text, own)) == 3
    assert _shown(text, other) == [] and _shown(text, "matrix") == []
    assert build_session_key(_source(_MEMBER if user == _ADMIN else _ADMIN)) not in text
    assert t("gateway.agents.active_agents", count=1) in text
    assert t("gateway.agents.async_jobs", count="").strip() not in text  # an ownerless count is not this chat's
    assert (t("gateway.resume.all_requires_admin") in text) is ("--all" in command)


@pytest.mark.asyncio
async def test_agents_in_an_idle_chat_says_nothing_is_running(busy_runner):
    """Work of other chats, the ownerless async job included, does not show even as "not idle"."""
    text = await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source("333")))
    assert t("gateway.agents.none") in text


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/agents --all", "/tasks \u2014all"], ids=["plain", "alias-ios-dash"])
async def test_agents_all_shows_every_chat_to_a_configured_admin(busy_runner, command):
    _set_admins(busy_runner, [_ADMIN])
    process_registry._running["proc-keyless"] = ProcessSession(id="proc-keyless", command="x", started_at=time.time())
    text = await busy_runner._handle_agents_command(MessageEvent(text=command, source=_source(_ADMIN)))

    assert all(len(_shown(text, name)) == 3 for name in ("admin", "member", "matrix"))
    # Each once, the process no session is recorded for included.
    assert "proc-keyless" in text and t("gateway.agents.running_processes", count=4) in text
    assert t("gateway.agents.async_jobs", count=1) in text
    assert t("gateway.resume.all_requires_admin") not in text
    # A Matrix key names the room, so it is fingerprinted even in a Telegram reply.
    assert "!room:example.org" not in text and "sha256:" in text


def _via(source, bot, runtime):
    """*source* as the bot of profile *bot* received it, its turns running in profile *runtime*."""
    source._identity = RoutingIdentity(transport_profile=bot, runtime_profile=runtime,
                                       authorization_home=Path("/none"), runtime_home=Path("/none"))
    return source


def _multiplexed(runner, monkeypatch, *, primary, admins):
    """One process per profile (the primary's and beta's), one ownerless async job; *admins* are the profiles
    listing the admin."""
    def config(profile):
        extra = {"allow_admin_from": [_ADMIN if profile in admins else "999"]}
        return GatewayConfig(multiplex_profiles=True, platforms={
            Platform.TELEGRAM: PlatformConfig(enabled=True, token="tok-TEST", extra=extra)})
    runner.config, runner._primary_profile_name = config(primary), primary
    runner._profile_configs = {"beta": config("beta")}
    keys = {name: build_session_key(_source(_MEMBER), profile=name) for name in (primary, "beta")}
    runner._running_agents = {key: SimpleNamespace(session_id=f"sid-{name}", model="m") for name, key in keys.items()}
    monkeypatch.setattr(process_registry, "_running", {
        f"proc-{name}": ProcessSession(id=f"proc-{name}", command="sleep", session_key=key, started_at=time.time())
        for name, key in {**keys, "handed-beta": "sid-beta", "unknown": "sid-gone"}.items()})


@pytest.mark.asyncio
@pytest.mark.parametrize("primary", ["default", "coder"])
@pytest.mark.parametrize("runtime", ["beta", "primary"])
async def test_agents_all_stays_in_the_profile_whose_admin_list_was_read(busy_runner, monkeypatch, primary, runtime):
    """An admin of beta only: neither beta's own chats nor one ``profile_routes`` runs in the primary
    profile may list the primary's work or the ownerless jobs."""
    _multiplexed(busy_runner, monkeypatch, primary=primary, admins={"beta"})
    source = _via(_source(_ADMIN), "beta", primary if runtime == "primary" else "beta")
    text = await busy_runner._handle_agents_command(MessageEvent(text="/agents --all", source=source))

    assert _shown(text, "beta") == ["sid-beta", "proc-beta"] and "proc-handed-beta" in text
    assert _shown(text, primary) == [] and "proc-unknown" not in text
    assert t("gateway.agents.async_jobs", count=0) in text


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("primary", ["default", "coder"])
async def test_agents_all_for_an_admin_of_the_primary_profile(busy_runner, monkeypatch, primary, pinned):
    _multiplexed(busy_runner, monkeypatch, primary=primary, admins={primary})
    source = _via(_source(_ADMIN), primary, primary) if pinned else _source(_ADMIN)
    text = await busy_runner._handle_agents_command(MessageEvent(text="/agents --all", source=source))

    assert _shown(text, primary) == [f"sid-{primary}", f"proc-{primary}"] and _shown(text, "beta") == []
    assert t("gateway.agents.async_jobs", count=1) in text


@pytest.mark.asyncio
@pytest.mark.parametrize(("command", "runtime", "listed"), [
    ("/agents", "beta", ["beta"]), ("/agents", "default", ["default"]),
    ("/agents --all", "beta", ["beta"]), ("/agents --all", "default", ["beta", "default"])])
async def test_agents_lists_a_resumed_api_sessions_jobs_of_its_own_profile_only(
        busy_runner, monkeypatch, tmp_path, command, runtime, listed):
    """An API client names its session: ``main`` exists in both profiles, each with a job, and chats of both resumed
    it. The bot is beta's, so ``--all`` covers beta's sessions, and the caller's own chat wherever it runs."""
    from terminal_backends.process_owner import profile_record

    _multiplexed(busy_runner, monkeypatch, primary="default", admins={"beta"})
    homes = {name: tmp_path / name for name in ("default", "beta")}
    for home in homes.values():
        home.mkdir()
    busy_runner.config._runtime_profile_homes = list(homes.items())
    monkeypatch.setattr(process_registry, "_running", {
        f"job-{name}": ProcessSession(id=f"job-{name}", command="sleep", session_key="main", started_at=time.time(),
                                      owner_home=profile_record(home)) for name, home in homes.items()})
    source = _source(_ADMIN)
    source._identity = RoutingIdentity(transport_profile="beta", runtime_profile=runtime,
                                       authorization_home=homes["beta"], runtime_home=homes[runtime])
    chats = {busy_runner._session_key_for_source(source), *busy_runner._running_agents}
    monkeypatch.setattr(busy_runner, "session_store", SimpleNamespace(
        session_keys_for=lambda sid: sorted(chats) if sid == "main" else [],
        lookup_by_session_key=lambda key: None, _entries={}), raising=False)
    text = await busy_runner._handle_agents_command(MessageEvent(text=command, source=source))
    assert [name for name in ("beta", "default") if f"job-{name}" in text] == listed


@pytest.mark.asyncio
async def test_agents_leaves_other_chats_processes_unexamined(busy_runner, monkeypatch):
    """Observing an exit can wait on a reader, so a chat's /agents does it for its own processes only."""
    examined = []
    monkeypatch.setattr(process_registry, "_reconcile_local_exit", lambda session: examined.append(session.id))
    await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source(_ADMIN)))
    assert examined == ["proc-admin"]


@pytest.mark.asyncio
async def test_agents_lists_a_process_a_subagent_handed_to_the_chats_agent(busy_runner):
    """A handoff keys the process by the parent's session id, not by the chat's route."""
    assert process_registry.transfer_ownership(
        "proc-admin", from_owner="", to_owner="sid-admin", to_task_id="sid-admin", to_session_key="sid-admin")
    for user, listed in ((_ADMIN, True), (_MEMBER, False)):
        text = await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source(user)))
        assert ("proc-admin" in text) is listed


@pytest.mark.asyncio
async def test_agents_lists_a_bg_run_and_its_processes_in_the_chat_that_started_it(busy_runner, monkeypatch):
    started = {}
    release = asyncio.Event()

    async def run(_prompt, _source, task_id, **_kwargs):
        monkeypatch.setitem(process_registry._running, "proc-bg", ProcessSession(
            id="proc-bg", command="make", session_key=task_id, started_at=time.time()))
        started["id"] = task_id
        await release.wait()

    busy_runner._background_tasks = set()
    monkeypatch.setattr(busy_runner, "_run_background_task", run, raising=False)
    monkeypatch.setattr(busy_runner, "_reply_anchor_for_event", lambda _event: None, raising=False)
    await busy_runner._handle_background_command(MessageEvent(text="/bg build it", source=_source("333")))
    await asyncio.sleep(0)
    first = started["id"]
    own = await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source("333")))
    other = await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source(_MEMBER)))
    release.set()
    await asyncio.gather(*busy_runner._background_tasks)
    # A persist_on_release process outlives the run, whatever other chats start meanwhile.
    await busy_runner._handle_background_command(MessageEvent(text="/bg more", source=_source(_MEMBER)))
    monkeypatch.delitem(process_registry._running, "proc-bg")
    monkeypatch.setitem(process_registry._running, "proc-left", ProcessSession(
        id="proc-left", command="serve", session_key=first, started_at=time.time()))
    await asyncio.gather(*busy_runner._background_tasks)
    gc.collect()
    after = await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source("333")))
    monkeypatch.delitem(process_registry._running, "proc-left")
    await busy_runner._handle_background_command(MessageEvent(text="/bg last", source=_source(_MEMBER)))
    await asyncio.gather(*busy_runner._background_tasks)
    assert first not in agents_listing._BG_CHATS  # an ended run without a process is forgotten

    assert "proc-left" in after and t("gateway.agents.async_jobs", count=1) not in after
    assert "proc-bg" in own and t("gateway.agents.async_jobs", count=1) in own
    assert "proc-bg" not in other and t("gateway.agents.async_jobs", count=1) not in other


async def _start_btw(runner, source, monkeypatch, release):
    store = AsyncMock(_store=runner.session_store)
    store.get_or_create_session.return_value = SimpleNamespace(
        session_id="sid-asker", session_key=runner._session_key_for_source(source))
    store.load_transcript.return_value = [{"role": "user", "content": "hi"}]
    monkeypatch.setattr(runner, "_async_session_store", store, raising=False)
    monkeypatch.setattr(runner, "_resolve_session_agent_runtime", lambda **_kwargs: ("m", {"api_key": "tok-TEST"}))
    monkeypatch.setattr(runner, "_reply_metadata", lambda _event: None)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: None)
    monkeypatch.setattr("agent.side_question.answer_side_question", lambda *_args, **_kwargs: release.wait(30) and "")
    await runner._handle_btw_command(MessageEvent(text="/btw why?", source=source))


async def _start_login(runner, source, monkeypatch, release):
    monkeypatch.setattr(anon_auth, "current_nous_state", lambda: None)
    monkeypatch.setattr(anon_auth, "run_sign_in", lambda **_kwargs: (None for _ in [release.wait(30)]))
    monkeypatch.setattr(runner, "_run_login_blocking", asyncio.to_thread)
    policy = SimpleNamespace(enabled=False)
    monkeypatch.setattr("gateway.slash_commands_login.policy_for_runner_source", lambda *_args: policy)
    await runner._handle_login_command(MessageEvent(text="/login", source=source))


async def _start_idle_compaction(runner, source, monkeypatch, release):
    monkeypatch.setattr(runner, "_cache_expiry_due_keys", lambda _busy: [
        (runner._session_key_for_source(source), None, "compact")])
    monkeypatch.setattr(runner, "_compact_before_cache_expiry", lambda *_args: asyncio.to_thread(release.wait, 30))
    await runner._compact_idle_sessions_before_cache_expiry()


@pytest.mark.asyncio
@pytest.mark.parametrize("start", [_start_btw, _start_login, _start_idle_compaction])
async def test_agents_counts_a_chats_async_job_for_that_chat_and_its_profiles_admin(busy_runner, monkeypatch, start):
    _multiplexed(busy_runner, monkeypatch, primary="default", admins={"beta"})
    busy_runner.session_store = MagicMock()
    busy_runner._background_tasks = set()
    release = threading.Event()

    async def jobs(user, command="/agents"):
        text = await busy_runner._handle_agents_command(
            MessageEvent(text=command, source=_via(_source(user), "beta", "beta")))
        return next((n for n in (0, 1, 2) if t("gateway.agents.async_jobs", count=n) in text), None)
    try:
        await start(busy_runner, _via(_source("333"), "beta", "beta"), monkeypatch, release)
        assert await jobs("333") == 1
        assert await jobs("444") is None  # another chat of the same profile
        assert await jobs(_ADMIN, "/agents --all") == 1
    finally:
        release.set()
        await asyncio.gather(*busy_runner._background_tasks)
    assert await jobs("333") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [None, "111", "222"], ids=["idle", "first-chat-runs", "second-chat-runs"])
async def test_agents_lists_a_handed_off_process_in_every_chat_on_its_conversation(
        busy_runner, monkeypatch, tmp_path, running):
    """After ``/resume`` in a second chat both are on the conversation the process was handed to."""
    store = busy_runner.session_store = SessionStore(tmp_path, busy_runner.config)
    first, second = (store.get_or_create_session(_source(user)) for user in ("111", "222"))
    store.get_or_create_session(_source("333"))
    store.switch_session(second.session_key, first.session_id)
    busy_runner._running_agents = {} if running is None else {
        build_session_key(_source(running)): SimpleNamespace(session_id=first.session_id, model="m")}
    monkeypatch.setattr(process_registry, "_running", {"proc-handed": ProcessSession(
        id="proc-handed", command="make", session_key=first.session_id, started_at=time.time())})

    listed = [user for user in ("111", "222", "333") if "proc-handed" in await busy_runner._handle_agents_command(
        MessageEvent(text="/agents", source=_source(user)))]
    assert listed == ["111", "222"]


@pytest.mark.asyncio
async def test_agents_lists_what_an_app_started_on_the_conversation_the_chat_resumed(monkeypatch):
    """The app's work on a conversation the chat had left keeps that conversation's detached key. The chat
    lists it once ``/resume`` brings the conversation back, and not while it is on another one."""
    runner, adapter, authority, source, sent, _ran, _gates, lane, ref = await _moved_on(monkeypatch)
    from tests.gateway.test_authority_lane_moves_on import _chat
    detached = authority.sessions[ref.session_id].route
    assert detached != lane
    runner._running_agents[detached] = SimpleNamespace(session_id="sid-app", model="m")
    monkeypatch.setattr(process_registry, "_running", {
        f"proc-{name}": ProcessSession(id=f"proc-{name}", command="make", session_key=key, started_at=time.time())
        for name, key in {"app": detached, "handed": ref.session_id}.items()})
    monkeypatch.setattr(process_registry, "_refresh_detached_session", lambda session: session)
    monkeypatch.setattr(process_registry, "_reconcile_local_exit", lambda session: None)
    monkeypatch.setattr(delegations, "list_async_delegations", lambda: [
        {"delegation_id": "goal-app", "status": "running", "session_key": detached}])

    async def listed():
        text = await runner._handle_agents_command(MessageEvent(text="/agents", source=source))
        return [marker for marker in ("sid-app", "proc-app", "goal-app", "proc-handed") if marker in text]
    assert await listed() == []
    await _chat(adapter, source, sent, "/resume First chat")
    assert await listed() == ["sid-app", "proc-app", "goal-app", "proc-handed"]
    runner._running_agents.pop(detached)
