"""``privacy.private_memory``: MEMORY.md and USER.md stay in the owner's private chat.

The setting is read from a real config.yaml, the owner rule is the real slash-access policy, and the
agent-side checks build a real ``AIAgent`` over a real memory store.
"""

import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from tests.cron.test_cron_memory_contract import _run_job_patches
from tests.cron.test_scheduler import _run_owned_job
from tests.tools.cronjob_approval_support import _CREATE, _asking, _mode_off, cron_store_env

_ON = "privacy:\n  private_memory: true\n"
_OWNER, _GUEST = "111", "222"
_NOTE, _PROFILE = "the vault code word is heron", "the owner is called Margarethe"


def _source(user=_OWNER, chat_type="dm", platform=Platform.TELEGRAM, chat_id=None, **extra):
    return SessionSource(platform=platform, user_id=user, chat_id=chat_id or user, chat_type=chat_type, **extra)


_WITHHELD = {
    "guest-dm": _source(_GUEST),
    "owner-in-group": _source(chat_type="group", chat_id="-100"),
    "owner-in-thread": _source(chat_type="thread", chat_id="-100", thread_id="7"),
    "group-dm": _source(shared_session=True),
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path, raising=False)
    (tmp_path / "memories").mkdir(exist_ok=True)
    (tmp_path / "memories" / "MEMORY.md").write_text(_NOTE, encoding="utf-8")
    (tmp_path / "memories" / "USER.md").write_text(_PROFILE, encoding="utf-8")
    (tmp_path / "config.yaml").write_text(_ON, encoding="utf-8")
    return tmp_path


@pytest.fixture
def runner(home):
    from gateway.run import GatewayRunner

    r = GatewayRunner.__new__(GatewayRunner)
    r.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="tok-TEST", extra={"allow_admin_from": [_OWNER]})})
    r._agent_cache, r._agent_cache_lock = {}, threading.Lock()
    r._prefill_messages, r._provider_routing = None, {}
    r._refresh_fallback_model = lambda: None
    r._idle_compact_after_for_source = lambda *_: 0
    r._release_evicted_agent_soft = lambda *_: None
    return r


def _turn_kwargs(runner, source):
    """The kwargs the real turn path hands ``AIAgent`` for *source*, or None when it reused the cached one."""
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext

    built = []
    ctx = TurnContext(session_key="k", session_id="s1", run_generation=1, user_config={}, enabled_toolsets=[],
                      source=source)
    ctx.AIAgent = lambda **kwargs: built.append(kwargs) or SimpleNamespace(**kwargs)
    TurnRunner(runner, ctx)._resolve_turn_agent({"model": "m", "runtime": {}}, "telegram", "", 10, None, {})
    return built[0] if built else None


@pytest.mark.parametrize("name", _WITHHELD)
def test_a_turn_outside_the_owners_private_chat_withholds_the_memory(runner, name):
    assert _turn_kwargs(runner, _WITHHELD[name])["withhold_saved_memory"] is True


def test_the_owners_private_chat_keeps_the_memory(runner):
    assert _turn_kwargs(runner, _source())["withhold_saved_memory"] is False


def test_a_local_chat_keeps_the_memory(runner):
    source = _source("op", platform=Platform.LOCAL, chat_id="local-chat")
    assert _turn_kwargs(runner, source)["withhold_saved_memory"] is False


def test_off_by_default(runner, home):
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    assert _turn_kwargs(runner, _WITHHELD["guest-dm"])["withhold_saved_memory"] is False


@pytest.mark.parametrize("text", ["privacy: [unterminated\n", 'privacy:\n  private_memory: "false"\n',
                                  "privacy:\n  private_memory:\n"], ids=["unreadable", "not-a-boolean", "blank"])
def test_a_setting_that_cannot_be_read_withholds(runner, home, text):
    (home / "config.yaml").write_text(text, encoding="utf-8")
    assert _turn_kwargs(runner, _WITHHELD["guest-dm"])["withhold_saved_memory"] is True


def test_a_blank_account_usage_setting_stays_off(runner, home):
    """``private_account_usage`` shares the reader; a blank value there has always meant off."""
    (home / "config.yaml").write_text("privacy:\n  private_account_usage:\n", encoding="utf-8")
    assert runner._private_account_usage_on(_WITHHELD["guest-dm"]) is False


def test_turning_the_setting_on_replaces_the_cached_agent(runner, home):
    guest = _WITHHELD["guest-dm"]
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    assert _turn_kwargs(runner, guest)["withhold_saved_memory"] is False
    assert _turn_kwargs(runner, guest) is None  # unchanged setting: the cached agent is reused
    (home / "config.yaml").write_text(_ON, encoding="utf-8")
    assert _turn_kwargs(runner, guest)["withhold_saved_memory"] is True


def test_a_room_turn_from_another_gateway_withholds(home, runner):
    from gateway.owner_privacy import withholds_saved_memory
    from gateway.platforms import api_server_room_dispatch
    from gateway.session_api_turn import api_execution

    api = _source("api", platform=Platform.API_SERVER, chat_id="api-chat")
    assert withholds_saved_memory(runner, api) is False  # the API key holder's own request
    token = api_execution.set({"settings": {"room_dispatch": {"room_id": "r"}}})
    try:
        assert withholds_saved_memory(runner, api) is True
    finally:
        api_execution.reset(token)
    assert api_server_room_dispatch.withholds_saved_memory({"room_id": "r"}) is True
    assert api_server_room_dispatch.withholds_saved_memory(None) is False


@pytest.mark.parametrize("room,withheld", [({"room_id": "r"}, True), (None, False)], ids=["room", "own-request"])
def test_the_api_server_hands_the_answer_to_its_agent(home, monkeypatch, room, withheld):
    from tests.gateway.test_api_server import _make_routing_adapter, _patch_create_agent_runtime

    built = {}
    _patch_create_agent_runtime(monkeypatch, {}, lambda **kwargs: built.update(kwargs) or SimpleNamespace(**kwargs))
    adapter = _make_routing_adapter({"alias": {"model": "global/model"}})
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    monkeypatch.setattr(adapter, "_session_model_override_for", lambda *_: None)
    policy = room and {"enabled_toolsets": ["memory"], "max_iterations": 3}
    with patch("gateway.hosted_room_execution_policy.RoomExecutionPolicy.from_mapping",
               lambda mapping: SimpleNamespace(**mapping)):
        adapter._create_agent(session_id="s1", route=adapter._resolve_route("alias"), room_dispatch=room,
                              room_execution_policy=policy)
    assert built["withhold_saved_memory"] is withheld


@pytest.mark.parametrize("source,withheld", [(_source(), False), (_WITHHELD["guest-dm"], True)],
                         ids=["owner-dm", "guest-dm"])
def test_a_refine_without_a_resident_agent_follows_its_chat(runner, source, withheld):
    from gateway.session_cold_review import cold_review_parent

    runner._resolve_turn_toolsets = lambda *_: (["memory"], [])
    runner._resolve_session_service_tier = lambda **_: None
    runner._resolve_session_reasoning_config = lambda **_: None
    runner._resolve_session_agent_runtime = lambda **_: ("m", {"api_key": "test-key"})
    runner._resolve_turn_agent_config = lambda _text, model, runtime, **_: {"model": model, "runtime": runtime}
    with patch("run_agent.AIAgent") as built, cold_review_parent(runner, source, "k", "s1"):
        pass
    assert built.call_args.kwargs["withhold_saved_memory"] is withheld


@pytest.mark.asyncio
@pytest.mark.parametrize("source,withheld", [(_source(), False), (_WITHHELD["owner-in-group"], True)],
                         ids=["owner-dm", "group"])
async def test_a_background_task_follows_its_chat(home, source, withheld):
    from tests.gateway.test_background_command import _make_runner

    bg = _make_runner()
    bg.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="tok-TEST")})
    adapter = AsyncMock()
    adapter.toolsets_for_source = MagicMock(return_value=None)
    adapter.extract_media = adapter.extract_images = lambda text: ([], text)
    bg.adapters[Platform.TELEGRAM] = adapter
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": "done", "messages": []}
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
            patch("run_agent.AIAgent", return_value=agent) as built:
        await bg._run_background_task("look around", source, "bg_test")
    assert built.call_args.kwargs["withhold_saved_memory"] is withheld


@pytest.mark.parametrize("source,cached,kept", [
    (_WITHHELD["guest-dm"], False, False), (_WITHHELD["guest-dm"], True, True), (_source(), False, True),
], ids=["guest-from-before", "guest-current", "owner"])
def test_a_command_does_not_use_an_agent_from_before_the_setting(runner, source, cached, kept):
    """/refine, /review and /btw fork the resident agent, prompt and memory included."""
    agent = SimpleNamespace(withhold_saved_memory=cached)
    runner._running_agents = {}
    runner._session_key_for_source = lambda _source: "k"
    runner._agent_cache["k"] = (agent, "sig")
    found = runner._idle_cached_agent_or_error(SimpleNamespace(source=source), "refine")[1]
    assert (found is agent) is kept


@pytest.mark.asyncio
@pytest.mark.parametrize("config,forks", [(_ON, False), ("model: {}\n", True)], ids=["on", "off"])
async def test_a_side_question_forks_an_older_agent_only_while_the_setting_is_off(runner, home, config, forks):
    (home / "config.yaml").write_text(config, encoding="utf-8")
    store = AsyncMock()
    store.get_or_create_session.return_value = SimpleNamespace(session_id="s1", session_key="k")
    store.load_transcript.return_value = [{"role": "user", "content": "hi"}]
    runner.session_store = store._store = MagicMock()
    runner._async_session_store, runner._background_tasks = store, set()
    runner._resolve_session_agent_runtime = lambda **_: ("m", {"api_key": "test-key"})
    runner._reply_metadata = lambda _event: None
    runner._delivery_adapter_for = lambda _source: None
    runner._session_key_for_source = lambda _source: "k"
    agent = SimpleNamespace(withhold_saved_memory=False)
    runner._agent_cache["k"] = (agent, "sig")
    with patch("agent.side_question.answer_side_question", return_value="ok") as answer:
        await runner._handle_btw_command(MessageEvent(text="/btw what?", source=_WITHHELD["guest-dm"]))
        for task in list(runner._background_tasks):
            await task
    assert answer.call_args.kwargs["parent_agent"] is (agent if forks else None)


def _agent(**kwargs):
    from run_agent import AIAgent

    return AIAgent(model="m", api_key="test-key", base_url="https://example.invalid/v1", quiet_mode=True,
                   enabled_toolsets=["memory", "file"], skip_context_files=True, **kwargs)


def test_a_withheld_agent_has_neither_the_files_nor_the_tool(home):
    from agent.conversation_loop import _stored_prompt_matches_runtime

    owner, guest = _agent(), _agent(withhold_saved_memory=True)
    try:
        shown, withheld = owner._build_system_prompt(), guest._build_system_prompt()
        assert _NOTE in shown and _PROFILE in shown and "memory" in owner.valid_tool_names
        assert _NOTE not in withheld and _PROFILE not in withheld
        assert "memory" not in guest.valid_tool_names and "read_file" in guest.valid_tool_names
        assert guest._memory_store is None
        # A prompt stored before the setting applied is rebuilt, never sent again; its own is reused.
        assert _stored_prompt_matches_runtime(owner, shown)
        assert not _stored_prompt_matches_runtime(guest, shown)
        assert _stored_prompt_matches_runtime(guest, withheld)
    finally:
        owner.close()
        guest.close()


def test_the_review_of_a_withheld_chat_withholds_too(home):
    from agent.background_review import _fork_init_kwargs

    guest = _agent(withhold_saved_memory=True)
    try:
        assert _fork_init_kwargs(guest, {}, True, 3)["withhold_saved_memory"] is True
    finally:
        guest.close()


def _job(chat_id):
    return {"id": "job", "name": "n", "prompt": "hi", "origin": {"platform": "telegram", "chat_id": chat_id}}


def _job_withholds(runner, job, sources):
    from cron.job_args import withholds_saved_memory
    from gateway import session_cron

    runner.session_store = SimpleNamespace(list_sessions=lambda: [
        SimpleNamespace(origin=source, transport_profile=None) for source in sources])
    token = session_cron.bind_execution(SimpleNamespace(runner=runner), "s", "job", "e")
    try:
        return withholds_saved_memory(job)
    finally:
        session_cron._execution.reset(token)


@pytest.mark.parametrize("chat_id,known,withheld", [
    (_OWNER, [_source()], False),
    (_GUEST, [_source(), _source(_GUEST)], True),
    ("-100", [_source(), _WITHHELD["owner-in-group"]], True),
    ("999", [_source()], True),
    (_OWNER, [_source(), _source("system:cron", chat_id=_OWNER)], False),
    # A cron delivery can open a direct chat's session without naming its person.
    (_OWNER, [_source(), _source(None, chat_id=_OWNER)], False),
    (_GUEST, [_source(_GUEST), _source(None, chat_id=_GUEST)], True),
    (_OWNER, [_source(None, chat_id=_OWNER)], True),
], ids=["owner-dm", "guest-dm", "group", "unknown-chat", "owner-dm-with-system-lane", "owner-dm-with-unnamed-lane",
        "guest-dm-with-unnamed-lane", "unnamed-lane-only"])
def test_a_job_follows_the_chat_it_was_made_in(runner, chat_id, known, withheld):
    assert _job_withholds(runner, _job(chat_id), known) is withheld


def test_a_job_ignores_the_same_chat_with_another_profiles_bot(runner, home):
    """Two bots of one gateway can serve the same user; only the job's own profile decides."""
    from gateway.profile_routing import ProfileRouteRejected

    other, retired = _source(_GUEST, chat_id=_OWNER, profile="other"), _source(chat_id=_OWNER, profile="retired")

    def scope_key(source):
        if source.profile == "retired":
            raise ProfileRouteRejected("retired", "retired")
        return home / "elsewhere" if source.profile else home

    runner._profile_scope_key_for_source = scope_key
    assert _job_withholds(runner, _job(_OWNER), [_source(), other, retired]) is False
    assert _job_withholds(runner, _job(_OWNER), [other]) is True


def test_the_owners_own_jobs_and_the_default_keep_the_memory(runner, home):
    assert _job_withholds(runner, {"id": "job", "prompt": "hi"}, []) is False
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    assert _job_withholds(runner, _job("999"), []) is False


@pytest.mark.parametrize("withheld", [True, False])
def test_the_scheduler_hands_the_answer_to_the_jobs_agent(tmp_path, withheld):
    with _run_job_patches(tmp_path) as (db, built), \
            patch("cron.job_args.withholds_saved_memory", return_value=withheld):
        _run_owned_job({"id": "job", "name": "n", "prompt": "hi", "model": "m"}, tmp_path, db)
    assert built.call_args.kwargs["withhold_saved_memory"] is withheld


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [True, False])
async def test_a_wake_of_a_session_repeats_the_request_to_withhold(api, owner, monkeypatch, asked):
    """A process or Kanban wake is a new API turn; over HTTP or in-process it says what the last turn said."""
    from gateway.session_api_turn import admit_api_turn
    from gateway.wake import deliver_wake
    from tests.gateway.test_proxy_mode import _FakeSession, _FakeSSEResponse

    admit_api_turn(api, session_id="chat", user_message="hi", conversation_history=[], withhold_saved_memory=asked)
    api._api_key = "key-TEST"
    post = _FakeSession(_FakeSSEResponse())
    post._response.read = AsyncMock()
    monkeypatch.setattr("aiohttp.ClientSession", lambda **_: post)
    await deliver_wake(api, text="done", session_id="chat")
    assert ("X-Hermes-Withhold-Memory" in post.captured_headers) is asked

    ran = AsyncMock(return_value=({}, {}))
    monkeypatch.setattr(api, "_run_agent", ran)
    await deliver_wake(api, text="done", session_id="chat", profile="served")
    assert ran.call_args.kwargs["withhold_saved_memory"] is asked


def test_the_memory_tool_comes_back_when_a_chat_is_allowed_it_again(home):
    """The rebuilt agent restores the session's saved tool list in the same process."""
    from agent.tool_snapshot import persist_agent_tool_names, restore_agent_tool_prefix

    pins = {}
    db = SimpleNamespace(update_session_tool_names=lambda sid, pin: pins.update({sid: json.loads(json.dumps(pin))}))
    agents = [_agent(withhold_saved_memory=withheld) for withheld in (True, True, False)]
    try:
        for agent in agents:
            agent._session_db, agent.session_id = db, "chat"
        before, unchanged, allowed = agents
        persist_agent_tool_names(before)
        sent = json.dumps(before.tools)
        restore_agent_tool_prefix(unchanged, pins["chat"])
        assert json.dumps(unchanged.tools) == sent
        restore_agent_tool_prefix(allowed, pins["chat"])
        assert "memory" in allowed.valid_tool_names
    finally:
        for agent in agents:
            agent.close()


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    yield from cron_store_env(tmp_path, monkeypatch)


def _in_turn(withheld, call):
    """The cronjob tool as a turn of an agent with (or without) the owner's memory calls it."""
    from tools.cronjob_turn_proposals import turn_job_proposals
    from tools.registry import registry

    with turn_job_proposals(SimpleNamespace(session_id="s", withhold_saved_memory=withheld)) as turn:
        result = json.loads(registry.dispatch("cronjob_manage", call))
        turn.result = {"completed": True}
    assert result["success"] is True, result
    return result


@pytest.mark.parametrize("card", [False, True], ids=["saved-at-once", "kept-on-the-turn-end-card"])
@pytest.mark.parametrize("withheld", [True, False])
def test_a_job_without_an_origin_follows_the_turn_that_made_it(runner, home, cron_store, monkeypatch, card, withheld):
    """/bg, a room turn and a cron run leave no origin on the jobs they make."""
    if card:
        _asking(monkeypatch, "once")
    else:
        _mode_off(monkeypatch)
    _in_turn(withheld, _CREATE)
    job, = cron_store.load_jobs()
    assert job["origin"] is None and ("withhold_saved_memory" in job) is withheld
    assert _job_withholds(runner, job, []) is withheld
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    assert _job_withholds(runner, job, []) is False


@pytest.mark.parametrize("withheld,edit,marked", [
    (True, {"prompt": "Tell a joke."}, True), (True, {"deliver": "telegram:-100"}, True),
    (True, {"attach_to_session": True}, True), (True, {"enabled_toolsets": ["web"]}, True),
    (True, {"schedule": "every 2h"}, False), (False, {"prompt": "Tell a joke."}, False),
    (True, {"schedule": "every 2h", "prompt": "Water", "deliver": "local", "script": "", "skills": []}, False),
], ids=["what-it-does", "where-it-reports", "who-reads-it", "its-tools", "when-it-runs", "by-the-owner",
        "when-it-runs-resending-the-rest"])
def test_an_edit_from_a_withheld_chat_takes_the_memory_from_the_job(home, cron_store, monkeypatch, withheld, edit, marked):
    _mode_off(monkeypatch)
    job = cron_store.create_job(prompt="Water", schedule="every day at 8am")
    _in_turn(withheld, {"action": "update", "job_id": job["id"], **edit})
    assert (cron_store.get_job(job["id"]).get("withhold_saved_memory") is True) is marked


@pytest.mark.parametrize("toolsets,marked", [
    (["file", "web"], False), (["file"], True), (["web", "file", "terminal"], True), (["web", "web", "file"], True),
], ids=["reordered", "one-fewer", "one-more", "one-twice"])
def test_an_edit_that_only_reorders_the_jobs_tools_keeps_the_memory(home, cron_store, monkeypatch, toolsets, marked):
    _mode_off(monkeypatch)
    job = cron_store.create_job(prompt="Water", schedule="every day at 8am", enabled_toolsets=["web", "file"])
    _in_turn(True, {"action": "update", "job_id": job["id"], "schedule": "every 2h", "enabled_toolsets": toolsets})
    assert (cron_store.get_job(job["id"]).get("withhold_saved_memory") is True) is marked


def test_a_turn_inside_a_withheld_turn_is_withheld(home):
    from tools.cronjob_turn_proposals import memory_withheld, turn_job_proposals

    outer, inner = SimpleNamespace(session_id="a", withhold_saved_memory=True), SimpleNamespace(session_id="b")
    with turn_job_proposals(outer), turn_job_proposals(inner):
        assert memory_withheld() is True
    assert memory_withheld() is False


@pytest.mark.parametrize("person,chat_type,withheld", [
    (_OWNER, "dm", False), (_GUEST, "dm", True), (None, "dm", True), (_OWNER, "group", True),
], ids=["owner", "guest", "nobody", "owner-in-group"])
def test_a_job_made_under_a_cron_delivery_belongs_to_who_made_it(runner, person, chat_type, withheld):
    """The owner's reply in a thread a delivery opened keeps that session's ``system:cron`` origin."""
    job = _job("D1")
    job["origin"]["user_id"] = person
    lane = _source("system:cron", chat_type, chat_id="D1", thread_id="7")
    assert _job_withholds(runner, job, [lane]) is withheld
    assert lane.user_id == "system:cron"  # the stored session is not rewritten


@pytest.mark.parametrize("person,chat_type,withheld", [
    (_OWNER, "dm", False), (_GUEST, "dm", True), (None, "dm", True), (_OWNER, "group", True),
], ids=["owner", "guest", "nobody-yet", "owner-in-group"])
def test_a_handoff_turn_follows_the_chat_it_lands_in(runner, home, person, chat_type, withheld):
    """Hermes sends the handoff turn itself; the real session store knows whose chat it is."""
    from gateway.session import SessionStore

    runner.session_store = SessionStore(home / "sessions", runner.config)
    if person:
        runner.session_store.get_or_create_session(_source(person, chat_type, chat_id="c1"))
    handoff = _source("system:handoff", chat_type, chat_id="c1")
    runner.session_store.get_or_create_session(handoff)
    assert _turn_kwargs(runner, handoff)["withhold_saved_memory"] is withheld


def test_a_direct_chat_whose_platform_names_nobody_follows_the_owner_rule(runner):
    """Without an admin list every direct chat is an owner's, one with no sender id included."""
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="tok-TEST")})
    for nobody in (None, "system:handoff"):
        assert _job_withholds(runner, _job("c1"), [_source(nobody, chat_id="c1")]) is False
    assert _job_withholds(runner, _job("c1"), [_source(None, "group", chat_id="c1")]) is True


@pytest.mark.parametrize("policy_source,withheld", [("bot_room", True), ("a2a", True), ("gui", False)])
def test_a_local_session_somebody_else_reads_withholds(hosted_owner, home, runner, policy_source, withheld):
    """A room member's or a peer agent's session is a local "dm", told apart only by the policy its creation
    stored; it is read outside the turn's policy scope too, where proxy mode asks."""
    from dataclasses import replace

    from gateway.owner_privacy import withholds_saved_memory
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC

    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(authority, loop, principal=principal, room_id="room", member_id="m",
                                 profile="owned", authorize=lambda *_: True)
    sid = rpc.create(profile="owned", source="bot_room", title="Group: room")["session_id"]
    source, adapter = authority.sessions[sid].source, authority.runner.adapters[Platform.LOCAL]
    assert adapter.policies[source.chat_id].source == "bot_room"
    adapter.policies[source.chat_id] = replace(adapter.policies[source.chat_id], source=policy_source)
    runner._adapter_for_source = lambda _source: adapter
    assert withholds_saved_memory(runner, source) is withheld
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    assert withholds_saved_memory(runner, source) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("source,sent", [(_source(), False), (_WITHHELD["owner-in-group"], True)], ids=["owner-dm", "group"])
async def test_proxy_mode_tells_the_remote_whose_chat_it_is(runner, monkeypatch, source, sent):
    from tests.gateway.test_proxy_mode import _FakeSession, _FakeSSEResponse, _patch_aiohttp

    monkeypatch.setenv("GATEWAY_PROXY_URL", "http://host:8642")
    runner.adapters = {}
    session = _FakeSession(_FakeSSEResponse(sse_chunks=["data: [DONE]\n\n"]))
    with _patch_aiohttp(session):
        await runner._run_agent_via_proxy(message="hi", context_prompt="", history=[], source=source, session_id="s1")
    assert ("X-Hermes-Withhold-Memory" in session.captured_headers) is sent


@pytest.mark.asyncio
@pytest.mark.parametrize("headers,withheld", [({"X-Hermes-Withhold-Memory": "1"}, True), ({}, False)], ids=["asked", "own-request"])
async def test_the_api_server_withholds_when_the_gateway_in_front_asks(home, monkeypatch, headers, withheld):
    """Even with its own setting off: the gateway in front knows the chat."""
    from aiohttp.test_utils import TestClient, TestServer
    from tests.gateway.test_api_server import _create_app, _make_routing_adapter, _patch_create_agent_runtime

    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    built = []

    def agent(**kwargs):
        built.append(kwargs["withhold_saved_memory"])
        fake = MagicMock(session_prompt_tokens=0, session_completion_tokens=0, session_total_tokens=0)
        fake.run_conversation.return_value = {"final_response": "ok", "messages": []}
        return fake

    _patch_create_agent_runtime(monkeypatch, {}, agent)
    async with TestClient(TestServer(_create_app(_make_routing_adapter({})))) as client:
        response = await client.post("/v1/chat/completions", headers=headers, json={
            "model": "hermes-agent", "messages": [{"role": "user", "content": "hi"}]})
        assert response.status == 200, await response.text()
    assert built == [withheld]


@pytest.mark.asyncio
async def test_the_request_to_withhold_reaches_the_session_authority(api, monkeypatch):
    admitted = AsyncMock(return_value=({"final_response": "ok"}, {}))
    monkeypatch.setattr("gateway.session_api_turn.run_api_turn", admitted)
    await api._run_agent(user_message="hi", conversation_history=[], withhold_saved_memory=True)
    assert admitted.call_args.kwargs["withhold_saved_memory"] is True


def test_an_admitted_api_turn_keeps_the_request_to_withhold(api, owner, runner, home):
    from gateway.owner_privacy import withholds_saved_memory
    from gateway.session_api_turn import admit_api_turn, api_execution, prepare_api_execution

    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    seen = {}
    for sid, extra in (("asked", {"withhold_saved_memory": True}), ("own", {})):
        _, ref, row = admit_api_turn(api, session_id=sid, user_message="hi", conversation_history=[], **extra)
        # The admitted turn, then a later one of the session that carries no settings of its own.
        for payload in (row["payload"], {"text": "wake"}):
            token = api_execution.set(prepare_api_execution(owner, ref, payload))
            try:
                seen.setdefault(sid, []).append(withholds_saved_memory(runner, owner.sessions[sid].source))
            finally:
                api_execution.reset(token)
        assert ("withhold_saved_memory" in row["payload"]["api_turn_v1"]["settings"]) is bool(extra)
    assert seen == {"asked": [True, True], "own": [False, False]}
