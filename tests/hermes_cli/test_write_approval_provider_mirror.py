"""An approved staged memory write reaches external memory providers.

With ``memory.write_approval: true`` the memory tool stages its write and returns ``staged: true``,
so ``MemoryManager.notify_memory_tool_write`` (correctly) mirrors nothing at tool-call time. The
write lands later, on ``/memory approve`` (CLI, TUI, gateway, hermes-write-judge), through
``hermes_cli.write_approval_commands``. That path must mirror it then, or a provider such as
Hindsight (``mirror_builtin_memory``) never sees an approved MEMORY.md/USER.md edit, while an
ungated write on the same profile does reach it.
"""

import json
import os
import shutil
import tempfile

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider


class _RecordingProvider(MemoryProvider):
    def __init__(self, *, fail: bool = False) -> None:
        self.calls = []
        self.initialized = []
        self.shut_down = 0
        self._fail = fail

    @property
    def name(self) -> str:
        return "recording"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self.initialized.append({"session_id": session_id, **kwargs})

    def get_tool_schemas(self):
        return []

    def shutdown(self) -> None:
        self.shut_down += 1

    def on_memory_write(self, action, target, content, metadata=None):
        if self._fail:
            raise RuntimeError("provider down")
        self.calls.append({"action": action, "target": target, "content": content,
                           "metadata": dict(metadata or {})})


@pytest.fixture
def hermes_home(monkeypatch):
    d = tempfile.mkdtemp(prefix="hermes_wa_mirror_")
    home = os.path.join(d, ".hermes")
    os.makedirs(home)
    monkeypatch.setenv("HERMES_HOME", home)
    yield home
    shutil.rmtree(d, ignore_errors=True)


def _config(**memory):
    import hermes_cli.config as cfg
    c = cfg.load_config()
    c.setdefault("memory", {}).update(memory)
    cfg.save_config(c)


def _store():
    from tools.memory_tool import MemoryStore
    store = MemoryStore()
    store.load_from_disk()
    return store


def _live_manager():
    mgr, provider = MemoryManager(), _RecordingProvider()
    mgr.add_provider(provider)
    return mgr, provider


def _stage_via_tool(store, **args):
    from tools.memory_tool import memory_tool
    result = memory_tool(store=store, **args)
    assert json.loads(result).get("staged") is True, result
    return result


def test_unstaged_write_reaches_provider_control(hermes_home):
    """Control: with the gate off the tool-call bridge mirrors the write."""
    _config(write_approval=False)
    store, (mgr, provider) = _store(), _live_manager()
    from tools.memory_tool import memory_tool
    args = {"action": "add", "target": "user", "content": "prefers terse replies"}
    mgr.notify_memory_tool_write(memory_tool(store=store, **args), args)
    assert [(c["action"], c["target"], c["content"]) for c in provider.calls] == [
        ("add", "user", "prefers terse replies")]


def test_approved_staged_write_reaches_live_provider(hermes_home):
    """CLI/TUI: the live agent's manager gets the approved write, once, after it lands."""
    _config(write_approval=True)
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    store, (mgr, provider) = _store(), _live_manager()
    args = {"action": "add", "target": "memory", "content": "deploys go through chezmoi"}
    mgr.notify_memory_tool_write(_stage_via_tool(store, **args), args)
    assert provider.calls == []  # staged: nothing landed yet, nothing mirrored

    pid = wa.list_pending(wa.MEMORY)[0]["id"]
    out = handle_pending_subcommand(wa.MEMORY, ["approve", pid], memory_store=store, memory_manager=mgr)
    assert out.startswith("Approved 1 ")
    assert store.memory_entries == ["deploys go through chezmoi"]
    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert (call["action"], call["target"], call["content"]) == ("add", "memory", "deploys go through chezmoi")
    assert call["metadata"]["write_origin"] == "write_approval"
    assert call["metadata"]["pending_id"] == pid


def test_approved_staged_write_reaches_provider_without_live_agent(hermes_home, monkeypatch):
    """Gateway / hermes-write-judge: no live agent, so the approve path opens the profile's own
    configured provider for the mirror and shuts it down afterwards."""
    _config(write_approval=True, provider="recording")
    provider = _RecordingProvider()
    import agent.agent_init_memory_provider as amp
    monkeypatch.setattr(amp, "resolve_memory_provider", lambda name, say=None, agent=None: provider)
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    store = _store()
    _stage_via_tool(store, action="add", target="user", content="lives in Chicago")
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store)
    assert out.startswith("Approved 1 ")
    assert [(c["action"], c["target"], c["content"]) for c in provider.calls] == [("add", "user", "lives in Chicago")]
    assert provider.initialized and provider.initialized[0]["hermes_home"] == hermes_home
    assert provider.shut_down == 1


def test_batch_approval_mirrors_each_mutating_op(hermes_home):
    _config(write_approval=True)
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    store, (mgr, provider) = _store(), _live_manager()
    store.add("memory", "old fact about staging db")
    _stage_via_tool(store, target="memory", operations=[
        {"action": "add", "content": "new fact one"},
        {"action": "remove", "old_text": "staging db"}])
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store, memory_manager=mgr)
    assert out.startswith("Approved 1 ")
    assert [(c["action"], c["content"]) for c in provider.calls] == [("add", "new fact one"), ("remove", "")]
    assert provider.calls[1]["metadata"]["previous_content"] == "old fact about staging db"


def test_failed_apply_and_reject_mirror_nothing(hermes_home):
    _config(write_approval=True)
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    store, (mgr, provider) = _store(), _live_manager()
    wa.stage_write(wa.MEMORY, {"action": "remove", "target": "memory", "old_text": "x"},
                   summary="legacy unpinned", origin="foreground")  # refused on approve: no matched_entry
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store, memory_manager=mgr)
    assert "Approved 0 " in out and "Failed:" in out
    _stage_via_tool(store, action="add", target="memory", content="rejected fact")
    pid = next(r["id"] for r in wa.list_pending(wa.MEMORY) if r["payload"].get("content") == "rejected fact")
    handle_pending_subcommand(wa.MEMORY, ["reject", pid], memory_store=store, memory_manager=mgr)
    assert provider.calls == []


def test_mirror_failure_never_undoes_or_fails_the_approval(hermes_home):
    """The write already landed in MEMORY.md; a provider error is logged, not reported as a failed approve."""
    _config(write_approval=True)
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    store = _store()
    mgr = MemoryManager()
    mgr.add_provider(_RecordingProvider(fail=True))
    _stage_via_tool(store, action="add", target="memory", content="kept even if mirror fails")
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store, memory_manager=mgr)
    assert out.startswith("Approved 1 ") and "Failed:" not in out
    assert store.memory_entries == ["kept even if mirror fails"]
    assert wa.pending_count(wa.MEMORY) == 0


def test_builtin_provider_config_opens_nothing(hermes_home, monkeypatch):
    """No external provider configured: approve never tries to load one."""
    _config(write_approval=True, provider="")
    import agent.agent_init_memory_provider as amp

    def _boom(*a, **k):
        raise AssertionError("must not resolve a provider when none is configured")
    monkeypatch.setattr(amp, "resolve_memory_provider", _boom)
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    store = _store()
    _stage_via_tool(store, action="add", target="memory", content="builtin only")
    assert handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store).startswith("Approved 1 ")


@pytest.mark.asyncio
async def test_gateway_memory_approve_offloads_off_event_loop_and_preserves_routed_profile(tmp_path, monkeypatch):
    """Gateway /memory approve must not block the asyncio event loop during provider init/shutdown
    (e.g. Hindsight writer.join(timeout=10.0)) and must keep the routed profile contextvar scope."""
    import asyncio
    import threading
    import gateway.run as gateway_run
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.session import SessionSource
    import agent.agent_init_memory_provider as amp

    default_home = tmp_path / "default"
    routed_home = tmp_path / "profiles" / "beta"
    default_home.mkdir()
    routed_home.mkdir(parents=True)
    monkeypatch.setattr(gateway_run, "_hermes_home", default_home)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    with _profile_runtime_scope(routed_home):
        _config(write_approval=True, provider="recording")
        _stage_via_tool(_store(), action="add", target="memory", content="routed gateway fact")

    entered_shutdown = threading.Event()
    release_shutdown = threading.Event()
    shutdown_released = False

    class _BlockingShutdownProvider(_RecordingProvider):
        def shutdown(self) -> None:
            nonlocal shutdown_released
            entered_shutdown.set()
            shutdown_released = release_shutdown.wait(timeout=1.5)
            super().shutdown()

    provider = _BlockingShutdownProvider()
    monkeypatch.setattr(amp, "resolve_memory_provider", lambda name, say=None, agent=None: provider)

    class _Runner(GatewayRunner):
        def __init__(self):
            self.config = GatewayConfig(multiplex_profiles=True)

        def _session_key_for_source(self, source):
            return "k"

        def _evict_cached_agent(self, session_key: str, *, commit_memory: bool = False,
                                release_after_turn: bool = False) -> None:
            pass

    event = MessageEvent(
        text="/memory approve all",
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1"),
    )
    runner = _Runner()
    loop_ticked_during_shutdown = False

    async def _unblock_from_loop() -> None:
        nonlocal loop_ticked_during_shutdown
        deadline = asyncio.get_running_loop().time() + 1.5
        while not entered_shutdown.is_set():
            if asyncio.get_running_loop().time() >= deadline:
                return
            await asyncio.sleep(0.01)
        loop_ticked_during_shutdown = True
        release_shutdown.set()

    with _profile_runtime_scope(routed_home):
        out, _ = await asyncio.gather(runner._handle_memory_command(event), _unblock_from_loop())

    assert loop_ticked_during_shutdown is True
    assert shutdown_released is True
    assert out.startswith("Approved 1 ")
    assert [(c["action"], c["target"], c["content"]) for c in provider.calls] == [
        ("add", "memory", "routed gateway fact")]
    assert provider.calls[0]["metadata"]["platform"] == "telegram"
    assert provider.calls[0]["metadata"]["write_origin"] == "write_approval"
    assert provider.initialized and provider.initialized[0]["hermes_home"] == str(routed_home)
    assert provider.shut_down == 1
    assert "routed gateway fact" in (routed_home / "memories" / "MEMORY.md").read_text()
    assert not (default_home / "memories" / "MEMORY.md").exists()
