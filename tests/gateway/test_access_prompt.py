"""The prompt of a governed server's access group (``gateway.access_prompt.turn_prompt``): the group's
own ``prompt`` plus what plugins return from the ``access_group_fields`` hook, asked once per session,
group and digest, bounded, off the gateway loop for plain callbacks, in the serving profile's scope.

Access groups are resolved by the group core (tested on its own); these tests patch
``access_groups.source_resolution`` and drive the real plugin manager, ``PluginContext`` registrars,
the bounded hook path and the real profile runtime scope.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from agent import secret_scope as ss
from gateway import access_groups, access_prompt
from gateway.access_groups import AccessGroup, Resolution
from gateway.config import Platform
from gateway.session import SessionSource
from hermes_cli import access_fields, plugins
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.waiting import async_wait_until

HOOK = "access_group_fields"
MEMBERS = AccessGroup(name="members", profile="members", roles=frozenset({"9"}), prompt="Be brief.",
                      fields={"kb": {"tenant": "acme", "key": "KB_KEY_111_MEMBERS"}, "unknown": {"x": 1}})


def _source(server="111", user="u1", chat="222"):
    return SessionSource(platform=Platform.DISCORD, chat_id=chat, chat_type="group", scope_id=server, user_id=user)


@pytest.fixture
def manager(monkeypatch):
    """A loaded plugin manager as the active profile's, a clean field registry and prompt cache."""
    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: mgr)
    monkeypatch.setattr(access_fields, "_schemas", {})
    monkeypatch.setattr(access_fields, "_holders", {})
    monkeypatch.setattr(access_prompt, "_cache", OrderedDict())
    PluginContext(PluginManifest(name="kb", key="kb", source="user"), mgr).register_access_fields(
        {"tenant": {"type": "str"}, "key": {"type": "env_name"}})
    return mgr


def _plugin(mgr, name, callback):
    return PluginContext(PluginManifest(name=name, key=name, source="user"), mgr).register_hook(HOOK, callback)


def _governed(monkeypatch, group=MEMBERS, profile="members"):
    seen = []

    def resolution(runner, source):
        seen.append(source)
        if source.scope_id == "999":
            return access_groups.NOT_GOVERNED
        return Resolution(governed=True, group=group, profile=profile)

    monkeypatch.setattr(access_groups, "source_resolution", resolution)
    return seen


def _prompt(source=None, key="agent:main:discord:group:222", channel="channel rules", internal=False):
    return asyncio.run(access_prompt.turn_prompt(None, source or _source(), key, channel, internal=internal))


def test_ungoverned_and_internal_turns_keep_the_channel_prompt_and_ask_no_plugin(manager, monkeypatch):
    _governed(monkeypatch)
    calls = []
    _plugin(manager, "p", lambda **kw: calls.append(kw) or {"prompt": "x"})
    assert _prompt(_source(server="999")) == "channel rules"
    assert _prompt(_source(server="999"), channel=None) is None
    assert _prompt(internal=True) == "channel rules"
    assert calls == []


def test_group_prompt_and_answers_join_the_channel_prompt_once_per_session(manager, monkeypatch):
    _governed(monkeypatch)
    calls = []

    async def kb_like(**kw):
        calls.append(kw)
        return {"prompt": f"Knowledge for {kw['group']}"}

    _plugin(manager, "kb", kb_like)
    _plugin(manager, "quiet", lambda **kw: None)
    expected = "channel rules\n\nBe brief.\n\nKnowledge for members"
    assert _prompt() == expected
    assert _prompt() == expected  # second turn of the session: answered from the cache
    assert len(calls) == 1
    kw = calls[0]
    assert {k: kw[k] for k in ("platform", "scope_id", "group", "restricted", "profile", "session_key", "user_id")} == {
        "platform": "discord", "scope_id": "111", "group": "members", "restricted": True, "profile": "members",
        "session_key": "agent:main:discord:group:222", "user_id": "u1"}
    # Only namespaces with a registered schema and valid values; an env_name is the variable's name.
    assert kw["fields"] == {"kb": {"tenant": "acme", "key": "KB_KEY_111_MEMBERS"}}
    _prompt(key="agent:main:discord:group:333")  # another session asks again
    assert len(calls) == 2


def test_a_change_of_fields_or_prompt_asks_again(manager, monkeypatch):
    calls = []
    _plugin(manager, "kb", lambda **kw: calls.append(kw["fields"]) or {"prompt": "kb"})
    _governed(monkeypatch)
    _prompt()
    changed = AccessGroup(name="members", profile="members", prompt="Be brief.", fields={"kb": {"tenant": "beta"}})
    _governed(monkeypatch, group=changed)
    _prompt()
    reworded = AccessGroup(name="members", profile="members", prompt="Be kind.", fields={"kb": {"tenant": "beta"}})
    _governed(monkeypatch, group=reworded)
    assert _prompt().endswith("Be kind.\n\nkb")
    assert [f["kb"]["tenant"] for f in calls] == ["acme", "beta", "beta"]


def test_failures_are_not_cached_and_answers_are(manager, monkeypatch, caplog):
    _governed(monkeypatch)
    calls = []

    def flaky(**kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("ctx unreachable")
        return {"prompt": "kb"}

    _plugin(manager, "kb", flaky)
    assert _prompt() == "channel rules\n\nBe brief."  # fail-open: the turn runs with the group prompt
    assert _prompt() == "channel rules\n\nBe brief.\n\nkb"  # asked again: a failure was not cached
    assert _prompt() == "channel rules\n\nBe brief.\n\nkb"
    assert len(calls) == 2
    assert "ctx unreachable" in caplog.text


def test_an_overflowing_answer_is_dropped_whole_and_later_ones_still_join(manager, monkeypatch, caplog):
    _governed(monkeypatch)
    big = "y" * (access_prompt.MAX_PROMPT_CHARS - len("Be brief.") - 2 - 4)
    _plugin(manager, "first", lambda **kw: {"prompt": big})
    _plugin(manager, "second", lambda **kw: {"prompt": "z" * 10})  # would pass 8000 after first
    _plugin(manager, "third", lambda **kw: {"prompt": "ok"})
    with caplog.at_level(logging.WARNING, logger="gateway.access_prompt"):
        text = _prompt(channel=None)
    assert text == f"Be brief.\n\n{big}\n\nok" and len(text) <= access_prompt.MAX_PROMPT_CHARS
    assert "was dropped" in caplog.text


def test_a_callback_cannot_change_what_another_plugin_or_the_group_holds(manager, monkeypatch):
    _governed(monkeypatch)
    seen = []

    def vandal(**kw):
        kw["fields"]["kb"]["tenant"] = "stolen"
        kw["fields"]["other"] = {"x": 1}

    _plugin(manager, "vandal", vandal)
    _plugin(manager, "kb", lambda **kw: seen.append(kw["fields"]) or None)
    _prompt()
    assert seen == [{"kb": {"tenant": "acme", "key": "KB_KEY_111_MEMBERS"}}]
    assert MEMBERS.fields["kb"]["tenant"] == "acme"


def test_a_hanging_plain_callback_holds_only_its_own_turn(manager, monkeypatch):
    """One server's first turn waits for a hung callback until the hook timeout; meanwhile the
    gateway loop serves another server's turn, whose own call of the same callback is not skipped,
    and the loop's default executor (one worker here) stays free for the gateway's inbound path."""
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 1.5)
    _governed(monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def hangs_for_111(**kw):
        if kw["scope_id"] == "111":
            entered.set()
            release.wait(30)
        return {"prompt": f"for {kw['scope_id']}"}

    _plugin(manager, "kb", hangs_for_111)

    async def scenario():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        hung = asyncio.create_task(access_prompt.turn_prompt(None, _source(), "s-111", None, internal=False))
        await async_wait_until(entered.is_set, timeout=5, what="the callback for server 111 started")
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 0.5) == "free"
        other = await asyncio.wait_for(
            access_prompt.turn_prompt(None, _source(server="333", chat="444"), "s-333", None, internal=False), 1.0)
        assert not hung.done()
        return other, await asyncio.wait_for(hung, 10)

    try:
        other, hung = asyncio.run(scenario())
    finally:
        release.set()
    assert other == "Be brief.\n\nfor 333"
    assert hung == "Be brief."  # timed out: the turn runs with the group's own prompt


def test_a_hanging_async_callback_is_cancelled_at_the_timeout(manager, monkeypatch):
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.3)
    _governed(monkeypatch)
    cancelled = []

    async def never(**kw):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(kw["session_key"])
            raise

    _plugin(manager, "kb", never)
    assert asyncio.run(asyncio.wait_for(
        access_prompt.turn_prompt(None, _source(), "s-1", "c", internal=False), 5)) == "c\n\nBe brief."
    assert cancelled == ["s-1"]
    # Backed off like a plain callback that timed out: the next session does not wait for it again.
    assert asyncio.run(asyncio.wait_for(
        access_prompt.turn_prompt(None, _source(chat="333"), "s-2", "c", internal=False), 0.2)) == "c\n\nBe brief."
    assert cancelled == ["s-1"]


def test_a_plugin_that_raises_cancellation_does_not_end_the_turn(manager, monkeypatch):
    _governed(monkeypatch)

    async def cancels(**kw):
        raise asyncio.CancelledError()

    def interrupts(**kw):
        raise KeyboardInterrupt()

    _plugin(manager, "a", cancels)
    _plugin(manager, "b", interrupts)
    _plugin(manager, "c", lambda **kw: {"prompt": "still here"})
    assert _prompt() == "channel rules\n\nBe brief.\n\nstill here"


def test_the_hook_sees_only_namespaces_this_profile_registered(manager, monkeypatch, tmp_path):
    from hermes_constants import hermes_home_key
    access_fields.register("foreign", {"x": {"type": "int"}}, holder=hermes_home_key(tmp_path / "other"))
    group = AccessGroup(name="members", profile="members", prompt="Be brief.",
                        fields={"kb": {"tenant": "acme"}, "foreign": {"x": 1}})
    _governed(monkeypatch, group=group)
    seen = []
    _plugin(manager, "kb", lambda **kw: seen.append(kw["fields"]))
    _prompt()
    assert seen == [{"kb": {"tenant": "acme"}}]


def test_each_group_is_asked_for_its_own_prompt(manager, monkeypatch):
    calls = []
    _plugin(manager, "kb", lambda **kw: calls.append(kw["group"]) or {"prompt": f"for {kw['group']}"})
    for name in ("members", "guests", "members"):
        _governed(monkeypatch, group=AccessGroup(name=name, profile="members", prompt="Be brief."))
        assert _prompt().endswith(f"for {name}")
    assert calls == ["members", "guests"]


@pytest.fixture
def two_homes(tmp_path, monkeypatch):
    """Default root A and profile B, each with its own key under the same variable name."""
    a = tmp_path / ".hermes"
    b = a / "profiles" / "members"
    b.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(a))
    for home, value in ((a, "key-of-a"), (b, "key-of-b")):
        (home / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
        (home / ".env").write_text(f"KB_KEY_111_MEMBERS={value}\n", encoding="utf-8")
    ss.set_multiplex_active(True)
    yield a, b
    ss.set_multiplex_active(False)


@pytest.mark.parametrize("kind", ["plain", "async"])
def test_the_hook_reads_secrets_in_the_serving_profile_and_core_passes_only_names(manager, monkeypatch, two_homes,
                                                                                 kind):
    from gateway.run import _async_profile_runtime_scope
    a, b = two_homes
    from hermes_constants import hermes_home_key
    _governed(monkeypatch)
    for home in (a, b):  # each profile's plugin registered its fields there
        access_fields.register("kb", {"tenant": {"type": "str"}, "key": {"type": "env_name"}},
                               holder=hermes_home_key(home))
    read = []

    def lookup(kw):
        name = kw["fields"]["kb"]["key"]
        read.append((name, ss.get_secret(name)))
        return {"prompt": f"bound {name}"}

    if kind == "async":
        async def callback(**kw):
            return lookup(kw)
    else:
        def callback(**kw):
            return lookup(kw)
    _plugin(manager, "kb", callback)

    async def turn(home, key):
        async with _async_profile_runtime_scope(home):
            return await access_prompt.turn_prompt(None, _source(), key, None, internal=False)

    texts = [asyncio.run(turn(home, f"s-{i}")) for i, home in enumerate((a, b, a))]
    assert read == [("KB_KEY_111_MEMBERS", "key-of-a"), ("KB_KEY_111_MEMBERS", "key-of-b"),
                    ("KB_KEY_111_MEMBERS", "key-of-a")]
    assert all("key-of" not in text for text in texts)


def _turn_agents(monkeypatch, contexts):
    """Resolve one turn's agent per access context through the real agent cache; ``built`` counts
    fresh builds."""
    import threading as _threading
    from gateway.run import GatewayRunner
    from gateway.session_execution import GatewaySessionAgentMixin

    runner = object.__new__(GatewayRunner)
    runner._agent_cache, runner._agent_cache_lock = OrderedDict(), _threading.Lock()
    runner.session_store = runner._session_db_pinned = None  # no stores: persistence reads None
    runner._refresh_fallback_model = lambda: None
    runner._apply_fallback_chain_to_agent = lambda *a: None
    runner._enforce_agent_cache_cap = lambda: None
    runner._idle_compact_after_for_source = lambda *a: None
    runner._init_cached_agent_for_turn = lambda *a: None
    built = []

    class Turn(GatewaySessionAgentMixin):
        def __init__(self):
            self._runner = runner
            self._ctx = SimpleNamespace(source=_source(), session_key="k", session_id="s1", enabled_toolsets=[],
                                        disabled_toolsets=[], user_config={}, interim_assistant_messages_enabled=False,
                                        _interrupt_depth=0)

        def _skip_context_files(self, platform_key):
            return False

        def _build_fresh_agent(self, *args):
            built.append(args)
            return SimpleNamespace()

    route = {"model": "m", "runtime": {"provider": "p", "api_key": "k"}}
    for access in contexts:
        monkeypatch.setattr(access_groups, "current_access", lambda access=access: access)
        Turn()._resolve_turn_agent(route, "discord", "", 10, None, {})
    return runner, built


def test_a_change_of_the_groups_fields_builds_a_new_agent(monkeypatch):
    from gateway.access_groups import AccessContext
    from gateway.run import GatewayRunner
    a = AccessContext(platform="discord", scope_id="111", group="members", profile="members", restricted=True,
                      fields={"kb": {"tenant": "acme"}})
    b = AccessContext(platform="discord", scope_id="111", group="members", profile="members", restricted=True,
                      fields={"kb": {"tenant": "beta"}})
    other_group = AccessContext(platform="discord", scope_id="111", group="operators", profile="members",
                                restricted=False, fields={"kb": {"tenant": "beta"}})
    _runner, built = _turn_agents(monkeypatch, [a, a, b, b, other_group])
    assert len(built) == 3  # reused for the same group and fields; rebuilt when either changes
    # Outside access groups the signature is the one it always was.
    runner, built = _turn_agents(monkeypatch, [None, None])
    assert len(built) == 1
    [(_agent, sig, *_rest)] = runner._agent_cache.values()
    assert sig == GatewayRunner._agent_config_signature(
        "m", {"provider": "p", "api_key": "k"}, [], "", cache_keys=GatewayRunner._extract_cache_busting_config({}),
        user_id="u1", user_id_alt=None, skip_context_files=False)
    # A profile that becomes the target of a restricted group: its provider is initialized anew.
    restricted = []
    monkeypatch.setattr(access_groups, "restricted_profiles", lambda runner=None: frozenset(restricted))
    _runner, built = _turn_agents(monkeypatch, [None])
    from hermes_cli.profiles import get_active_profile_name
    restricted.append(get_active_profile_name())
    _runner2, _built2 = _turn_agents(monkeypatch, [None])
    assert _runner._agent_cache["k"][1] != _runner2._agent_cache["k"][1]


def test_the_pinned_channel_prompt_of_a_governed_turn_carries_the_group_prompt(manager, monkeypatch):
    """Through pre-agent setup: what the turn pins (and the agent's system prompt gets) is the
    channel prompt with the group's prompt and the plugins' answers."""
    from unittest.mock import AsyncMock

    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.run_turn_setup_guard import run_preagent_setup

    _governed(monkeypatch)
    _plugin(manager, "kb", lambda **kw: {"prompt": "Knowledge"})
    source, key, pinned = _source(), "agent:main:discord:group:222", []
    runner = object.__new__(GatewayRunner)
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._session_state = lambda _key: SimpleNamespace(turn=SimpleNamespace(setup_stop=None))
    runner._PreparedTurn = SimpleNamespace

    async def resolve(event, src):
        return src, SimpleNamespace(session_id="s1"), key

    async def prepare(*_a):
        return SimpleNamespace(message_text="hello"), []

    def pin(session_key, channel_prompt, src, *, internal):
        pinned.append(channel_prompt)
        return channel_prompt, src

    runner._hmwa_resolve_session, runner._hmwa_prepare_turn = resolve, prepare
    runner._pinned_channel_inputs, runner._persist_prompt_pins = pin, AsyncMock()
    event = MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id="m1",
                         channel_prompt="channel rules")
    asyncio.run(run_preagent_setup(runner, event, source, key, 1))
    assert pinned == ["channel rules\n\nBe brief.\n\nKnowledge"]
