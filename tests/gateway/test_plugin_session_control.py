"""Tests for the plugin session-control API: ``PluginContext.list_running_sessions`` /
``interrupt_session`` (manager slot + process-wide publish in ``hermes_cli.plugins``, gateway host
in ``gateway/run_plugin_session_control.py``).

Mirrors ``test_plugin_message_injection.py``: the runner is a ``GatewayRunner`` built without
``__init__``; the interrupt path is exercised end to end from the ctx call through the manager slot
to the scheduled gateway-loop coroutine."""
import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL
from gateway.session import SessionEntry, SessionSource, SessionStore
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from persistence.core.errors import AuthorityRefusal

PLUGIN_ID = "notify-plugin"


def _entry(*, session_key="agent:main:telegram:dm:42", session_id="session-42") -> SessionEntry:
    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42", user_name="tester",
    )
    now = datetime.now()
    return SessionEntry(
        session_key=session_key, session_id=session_id, created_at=now, updated_at=now,
        origin=source, platform=Platform.TELEGRAM,
    )


def _runner(entry: SessionEntry | None) -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.session_store = SimpleNamespace(
        lookup_by_session_key=lambda key: entry if entry is not None and key == entry.session_key else None,
    )
    runner._running = True
    runner._draining = False
    runner._background_tasks = set()
    runner._gateway_loop = None
    runner._running_agent_items = lambda: []
    # The profile boundary reads the served-profile registry; pin it so the tests exercise the
    # key-level checks, not home bookkeeping (the injection tests do the same by construction).
    runner._served_profile_for_home = lambda home: "main" if home is not None else None
    return runner


def _fake_authority(entry: SessionEntry, *, generation=7) -> SimpleNamespace:
    return SimpleNamespace(
        profile_id="main",
        sessions={entry.session_id: object()},
        logical_owner=lambda sid: sid,
        _handle=lambda ref: SimpleNamespace(execution_generation=generation),
        interrupt=AsyncMock(),
    )


def _context(manager: PluginManager) -> PluginContext:
    return PluginContext(
        PluginManifest(name=PLUGIN_ID, key=PLUGIN_ID, source="user"), manager,
    )


# --------------------------------------------------------------------------- manager slot


def test_manager_session_control_slot_is_owner_safe():
    manager = PluginManager()
    owner = object()
    control = MagicMock(return_value=True)

    assert manager.has_gateway_session_control is False
    manager.set_gateway_session_control(owner, control)
    assert manager.has_gateway_session_control is True
    assert manager.gateway_session_control(op="list") is True
    control.assert_called_once_with(op="list")

    # A stale owner cannot clear a newer host.
    manager.set_gateway_session_control(object(), MagicMock(return_value=False))
    manager.clear_gateway_session_control(owner)
    assert manager.has_gateway_session_control is True

    manager.clear_gateway_session_control(manager._gateway_session_control[0])
    assert manager.has_gateway_session_control is False
    assert manager.gateway_session_control(op="list") is False


def test_install_and_clear_gateway_session_control_preserves_newer_owner():
    runner = _runner(_entry())
    manager = PluginManager()

    # The runner publishes process-wide; expose this standalone manager through the legacy slot.
    with patch("hermes_cli.plugins._plugin_manager", manager):
        runner._install_plugin_session_control()
        assert manager.has_gateway_session_control is True

        runner._clear_plugin_session_control()
        assert manager.has_gateway_session_control is False

        runner._install_plugin_session_control()

        newer_owner = MagicMock()
        newer_control = MagicMock(return_value=True)
        manager.set_gateway_session_control(newer_owner, newer_control)
        runner._clear_plugin_session_control()

    assert manager.has_gateway_session_control is True
    assert manager.gateway_session_control(value="kept") is True
    newer_control.assert_called_once_with(value="kept")


# --------------------------------------------------------------------------- enumeration


def test_list_returns_only_own_profile_running_sessions():
    entry = _entry()
    runner = _runner(entry)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local", platform="telegram")
    runner._running_agent_items = lambda: [(entry.session_key, agent)]

    entries = runner._plugin_list_running_sessions(plugin_home=None, plugin_id=PLUGIN_ID)
    assert entries == [{
        "session_key": entry.session_key, "session_id": entry.session_id, "model": "llama3-local",
        "platform": "telegram", "pending": False,
    }]


def test_list_marks_pending_queued_turns_and_skips_foreign_profiles(tmp_path):
    entry = _entry()
    foreign = _entry(session_key="agent:other:telegram:dm:99", session_id="session-99")
    runner = _runner(entry)
    # Both sessions live in the store (it is shared across profiles); the foreign one belongs to
    # another profile's session, so the key-level check has something to refuse.
    entries_by_key = {entry.session_key: entry, foreign.session_key: foreign}
    runner.session_store = SimpleNamespace(lookup_by_session_key=entries_by_key.get)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local", platform="telegram")
    runner._running_agent_items = lambda: [
        (entry.session_key, _AGENT_PENDING_SENTINEL),  # queued follow-up: adopting, no agent yet
        (foreign.session_key, agent),                  # another profile's session
    ]

    # Standalone gateway: the profile boundary is the served home, and a standalone runner's
    # agent map holds only its own sessions — the foreign key passes admissibility. The pending
    # sentinel is listed (with pending: true) so a plugin waiting for a true idle boundary sees
    # queued work; it has no agent yet, so model/platform are None.
    entries = runner._plugin_list_running_sessions(plugin_home=None, plugin_id=PLUGIN_ID)
    assert entries == [
        {"session_key": entry.session_key, "session_id": None, "model": None,
         "platform": None, "pending": True},
        {"session_key": foreign.session_key, "session_id": entry.session_id,
         "model": "llama3-local", "platform": "telegram", "pending": False},
    ]

    # Multiplexing with a plugin home: the key names the owner. The key namespace "main" is the
    # profile "default", so a plugin served that home owns this session: its own pending entry
    # survives while the foreign key is refused.
    runner._served_profile_for_home = lambda home: "default"
    runner.config = SimpleNamespace(multiplex_profiles=True)
    entries = runner._plugin_list_running_sessions(plugin_home=tmp_path, plugin_id=PLUGIN_ID)
    assert entries == [{"session_key": entry.session_key, "session_id": None, "model": None,
                        "platform": None, "pending": True}]


# --------------------------------------------------------------------------- interrupt


@pytest.mark.asyncio
async def test_interrupt_accepts_and_runs_the_managed_worker_stop(tmp_path):
    entry = _entry()
    runner = _runner(entry)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local")
    runner._running_agent_items = lambda: [(entry.session_key, agent)]
    runner._gateway_loop = asyncio.get_running_loop()
    authority = _fake_authority(entry)

    with patch("gateway.session_authorities.authority_for_home", return_value=authority), \
            patch("gateway.session_managed_worker.interrupt_managed", return_value=True) as managed:
        assert runner._plugin_interrupt_session(
            entry.session_key, plugin_home=tmp_path, plugin_id=PLUGIN_ID,
        ) is True
        task = next(iter(runner._background_tasks))
        await asyncio.gather(task, return_exceptions=True)

    managed.assert_called_once()
    args = managed.call_args.args
    assert args[0] is authority
    actor = args[1]
    assert actor.subject == f"plugin:{PLUGIN_ID}" and actor.profile_id == "main"
    assert actor.capabilities == frozenset({"session:control"})
    assert args[2].profile_id == "main" and args[2].session_id == entry.session_id
    assert args[3] == 7
    authority.interrupt.assert_not_awaited()


@pytest.mark.asyncio
async def test_interrupt_falls_back_to_the_authority_when_not_managed(tmp_path):
    entry = _entry()
    runner = _runner(entry)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local")
    runner._running_agent_items = lambda: [(entry.session_key, agent)]
    runner._gateway_loop = asyncio.get_running_loop()
    authority = _fake_authority(entry)

    with patch("gateway.session_authorities.authority_for_home", return_value=authority), \
            patch("gateway.session_managed_worker.interrupt_managed", return_value=False):
        assert runner._plugin_interrupt_session(
            entry.session_key, plugin_home=tmp_path, plugin_id=PLUGIN_ID,
        ) is True
        task = next(iter(runner._background_tasks))
        await asyncio.gather(task, return_exceptions=True)

    authority.interrupt.assert_awaited_once()
    actor, ref, generation = authority.interrupt.await_args.args
    assert actor.subject == f"plugin:{PLUGIN_ID}"
    assert ref.session_id == entry.session_id and generation == 7


@pytest.mark.asyncio
async def test_interrupt_stale_generation_is_a_noop(tmp_path):
    entry = _entry()
    runner = _runner(entry)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local")
    runner._running_agent_items = lambda: [(entry.session_key, agent)]
    runner._gateway_loop = asyncio.get_running_loop()
    authority = _fake_authority(entry)
    authority.interrupt = AsyncMock(side_effect=AuthorityRefusal("stale_generation"))

    with patch("gateway.session_authorities.authority_for_home", return_value=authority), \
            patch("gateway.session_managed_worker.interrupt_managed", return_value=False):
        assert runner._plugin_interrupt_session(
            entry.session_key, plugin_home=tmp_path, plugin_id=PLUGIN_ID,
        ) is True
        task = next(iter(runner._background_tasks))
        # The turn settled in between: the coroutine absorbs the refusal, nothing propagates.
        assert await asyncio.gather(task, return_exceptions=True) == [False]


def test_interrupt_refuses_stopped_or_closed_gateway():
    runner = _runner(_entry())
    loop = MagicMock()
    loop.is_closed.return_value = False
    runner._gateway_loop = loop

    runner._running = False
    assert runner._plugin_interrupt_session("key", plugin_home=None, plugin_id=PLUGIN_ID) is False
    runner._running = True

    runner._gateway_loop = None
    assert runner._plugin_interrupt_session("key", plugin_home=None, plugin_id=PLUGIN_ID) is False

    runner._gateway_loop = loop
    loop.is_closed.return_value = True
    assert runner._plugin_interrupt_session("key", plugin_home=None, plugin_id=PLUGIN_ID) is False
    loop.call_soon_threadsafe.assert_not_called()


def test_interrupt_refuses_key_with_no_running_turn():
    entry = _entry()
    runner = _runner(entry)  # unknown key: admissible, but nothing is running under it
    assert runner._plugin_interrupt_session(
        "agent:main:telegram:dm:77", plugin_home=None, plugin_id=PLUGIN_ID,
    ) is False
    assert runner._background_tasks == set()


def test_interrupt_refuses_a_pending_queued_turn():
    entry = _entry()
    runner = _runner(entry)  # the session has a queued follow-up, but no running turn to stop
    loop = MagicMock()
    loop.is_closed.return_value = False
    runner._gateway_loop = loop
    runner._running_agent_items = lambda: [(entry.session_key, _AGENT_PENDING_SENTINEL)]

    assert runner._plugin_interrupt_session(
        entry.session_key, plugin_home=None, plugin_id=PLUGIN_ID,
    ) is False
    assert runner._background_tasks == set()


def test_interrupt_refuses_foreign_profile_session():
    entry = _entry()
    runner = _runner(entry)
    runner.config = SimpleNamespace(multiplex_profiles=True)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local")
    runner._running_agent_items = lambda: [("agent:other:telegram:dm:99", agent)]

    assert runner._plugin_interrupt_session(
        "agent:other:telegram:dm:99", plugin_home=None, plugin_id=PLUGIN_ID,
    ) is False
    assert runner._background_tasks == set()


def test_interrupt_refuses_without_a_serving_authority(tmp_path):
    entry = _entry()
    runner = _runner(entry)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local")
    runner._running_agent_items = lambda: [(entry.session_key, agent)]

    with patch("gateway.session_authorities.authority_for_home", return_value=None):
        assert runner._plugin_interrupt_session(
            entry.session_key, plugin_home=tmp_path, plugin_id=PLUGIN_ID,
        ) is False
    assert runner._background_tasks == set()


def test_interrupt_refuses_when_the_session_has_no_generation(tmp_path):
    entry = _entry()
    runner = _runner(entry)
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local")
    runner._running_agent_items = lambda: [(entry.session_key, agent)]
    authority = _fake_authority(entry)
    authority._handle = lambda ref: (_ for _ in ()).throw(AuthorityRefusal("not_found"))

    with patch("gateway.session_authorities.authority_for_home", return_value=authority):
        assert runner._plugin_interrupt_session(
            entry.session_key, plugin_home=tmp_path, plugin_id=PLUGIN_ID,
        ) is False
    assert runner._background_tasks == set()


def test_unknown_session_control_operation_is_refused():
    runner = _runner(_entry())
    control_kwargs = {
        "op": "explode", "session_key": None, "plugin_home": None, "plugin_id": PLUGIN_ID,
    }
    assert runner._plugin_session_control(**control_kwargs) is False


# --------------------------------------------------------------------------- ctx routing


def test_ctx_lists_and_interrupts_through_the_live_gateway(tmp_path):
    manager = PluginManager()
    context = _context(manager)
    control = MagicMock(return_value=[{"session_key": "agent:main:telegram:dm:42"}])
    manager.set_gateway_session_control(object(), control)
    context._gateway_session_control_allowed = lambda: True

    listed = context.list_running_sessions()
    assert listed == [{"session_key": "agent:main:telegram:dm:42"}]
    assert control.call_args.kwargs["op"] == "list"
    assert control.call_args.kwargs["plugin_id"] == PLUGIN_ID

    control.return_value = True
    assert context.interrupt_session("agent:main:telegram:dm:42") is True
    assert control.call_args.kwargs["op"] == "interrupt"
    assert control.call_args.kwargs["session_key"] == "agent:main:telegram:dm:42"


def test_ctx_interrupt_is_denied_without_the_opt_in():
    manager = PluginManager()
    context = _context(manager)
    control = MagicMock(return_value=True)
    manager.set_gateway_session_control(object(), control)

    assert context.interrupt_session("agent:main:telegram:dm:42") is False
    control.assert_not_called()


def test_ctx_fails_closed_without_a_live_gateway():
    manager = PluginManager()
    context = _context(manager)

    assert context.list_running_sessions() == []
    assert context.interrupt_session("agent:main:telegram:dm:42") is False


def test_ctx_interrupt_survives_a_broken_gateway():
    manager = PluginManager()
    context = _context(manager)
    manager.set_gateway_session_control(object(), MagicMock(side_effect=RuntimeError("boom")))

    assert context.list_running_sessions() == []
    context._gateway_session_control_allowed = lambda: True
    assert context.interrupt_session("agent:main:telegram:dm:42") is False


# --------------------------------------------------------------------------- end to end


@pytest.mark.asyncio
async def test_gateway_end_to_end_from_plugin_context(tmp_path):
    """The full path a plugin uses: install the host on startup, call through the ctx, and the
    gateway interrupts the session's turn through the canonical authority path."""
    from gateway.config import GatewayConfig

    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42", user_name="tester",
    )
    entry = store.get_or_create_session(source)

    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner._running = True
    runner._draining = False
    runner._background_tasks = set()
    runner._gateway_loop = asyncio.get_running_loop()
    agent = SimpleNamespace(session_id=entry.session_id, model="llama3-local", platform=Platform.TELEGRAM)
    runner._running_agent_items = lambda: [(entry.session_key, agent)]
    runner._served_profile_for_home = lambda home: "main" if home is not None else None
    authority = _fake_authority(entry)

    manager = PluginManager()
    context = _context(manager)
    context._gateway_session_control_allowed = lambda: True

    with patch("hermes_cli.plugins._plugin_manager", manager), \
            patch("gateway.session_authorities.authority_for_home", return_value=authority), \
            patch("gateway.session_managed_worker.interrupt_managed", return_value=False):
        runner._install_plugin_session_control()
        try:
            listed = context.list_running_sessions()
            assert [row["session_key"] for row in listed] == [entry.session_key]
            assert listed[0]["model"] == "llama3-local"
            assert listed[0]["platform"] == "telegram"  # enum normalized by the gateway helper
            assert listed[0]["pending"] is False

            assert context.interrupt_session(entry.session_key) is True
            task = next(iter(runner._background_tasks))
            await asyncio.gather(task, return_exceptions=True)
            authority.interrupt.assert_awaited_once()
        finally:
            runner._clear_plugin_session_control()

    assert manager.has_gateway_session_control is False