"""A finished turn hands its transcript to memory without scrubbing the whole chat on the turn's thread (#175168)."""
import threading

import pytest

import agent.memory_manager.manager as mm
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value

_KEY = "sk-proj-abc123def456ghi789jkl012"


class _Recorder(MemoryProvider):
    name = "recorder"

    def __init__(self):
        self.calls = []

    def initialize(self, session_id="", **kw): pass
    def is_available(self): return True
    def get_tool_schemas(self): return []
    def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None): self.calls.append(("sync", messages))
    def on_session_end(self, messages): self.calls.append(("end", messages))
    def on_session_switch(self, new_session_id, **kw): self.calls.append(("switch", new_session_id))


@pytest.fixture
def manager():
    mgr, provider = MemoryManager(), _Recorder()
    mgr.add_provider(provider)
    yield mgr, provider
    mgr.shutdown_all()


def _chat(rows):
    return [{"role": "tool", "content": f"output {i}", "extra": {"n": [f"nested {i}"]}} for i in range(rows)]


def _count_scrubs(monkeypatch):
    seen, real = [], mm._scrub
    monkeypatch.setattr(mm, "_scrub", lambda text, **kw: (seen.append((threading.get_ident(), text)), real(text, **kw))[1])
    return seen


def test_the_turn_thread_scrubs_nothing_and_later_turns_scrub_only_new_text(manager, monkeypatch):
    mgr, provider = manager
    seen, chat = _count_scrubs(monkeypatch), _chat(50)
    mgr.sync_all("hello", "first reply", messages=chat)
    assert mgr.flush_pending(5)
    assert threading.get_ident() not in {thread for thread, _ in seen}

    seen.clear()
    chat.append({"role": "tool", "content": f"key {_KEY}"})
    mgr.sync_all("hello", "second reply", messages=chat)
    assert mgr.flush_pending(5)
    assert {text for _, text in seen} == {"second reply", f"key {_KEY}"}
    assert len(provider.calls) == 2 and _KEY not in repr(provider.calls)


def test_a_reused_scrub_follows_new_secrets_and_new_learned_tokens(manager):
    mgr, provider = manager
    token = _KEY.removeprefix("sk-proj-")
    chat = [{"role": "assistant", "content": f"it was {_KEY}"}, {"role": "tool", "content": "pw hunter2hunter2"}]
    try:
        mgr.sync_all("a", "b", messages=chat)
        assert mgr.flush_pending(5) and "hunter2hunter2" in repr(provider.calls[-1])
        register_vault_redaction_value("hunter2hunter2")
        mgr.sync_all("a", "b", messages=chat)
        clear_vault_redaction_values()  # right after the turn: the hand-off still counts as made before it
        assert mgr.flush_pending(5)
        assert "hunter2hunter2" not in repr(provider.calls[-1]) and token not in repr(provider.calls[-1])
    finally:
        clear_vault_redaction_values()


def test_the_provider_gets_the_transcript_as_it_was_at_turn_end(manager, monkeypatch):
    mgr, provider = manager
    gate, real = threading.Event(), mm._scrub
    monkeypatch.setattr(mm, "_scrub", lambda text, **kw: (gate.wait(5), real(text, **kw))[1])
    chat = _chat(3)
    mgr.sync_all("a", "b", messages=chat)
    chat[0]["extra"]["n"][0] = "rewritten"
    chat[1]["content"] = "compacted"
    del chat[2]
    gate.set()
    assert mgr.flush_pending(5)
    assert provider.calls == [("sync", _chat(3))]


@pytest.mark.parametrize("boundary", ["on_session_end", "on_session_switch", "shutdown_all"])
def test_a_session_boundary_keeps_the_turn_that_is_still_being_scrubbed(manager, monkeypatch, boundary):
    mgr, provider = manager
    started, gate, real = threading.Event(), threading.Event(), mm._scrub
    monkeypatch.setattr(mm, "_scrub", lambda text, **kw: (started.set(), gate.wait(5), real(text, **kw))[2])
    mgr.sync_all("a", "b", messages=_chat(1))
    assert started.wait(5)
    threading.Event().wait(0.2)  # health: allow HX013 -- the user's pause is the input: it is what the queued write is owed
    threading.Timer(0.05, gate.set).start()
    {"on_session_end": lambda: mgr.on_session_end([]), "on_session_switch": lambda: mgr.on_session_switch("next"),
     "shutdown_all": mgr.shutdown_all}[boundary]()
    assert provider.calls and provider.calls[0][0] == "sync"


_NEXT_TURN = {
    "on_turn_start": lambda mgr: mgr.on_turn_start(2, "and now?"),
    "prefetch_all": lambda mgr: mgr.prefetch_all("and now?"),
    "handle_tool_call": lambda mgr: mgr.handle_tool_call("recorder_read", {}),
    "on_memory_write": lambda mgr: mgr.on_memory_write("add", "memory", "fact"),
    "on_pre_compress": lambda mgr: mgr.on_pre_compress([]),
    "on_delegation": lambda mgr: mgr.on_delegation("task", "result"),
}


@pytest.mark.parametrize("call", _NEXT_TURN)
def test_no_provider_call_overtakes_a_turn_that_is_still_being_scrubbed(monkeypatch, call):
    """A fact corrected in one turn is what the next turn reads, however soon it comes."""
    mgr, provider = MemoryManager(), _Recorder()
    seen_at_call = []
    provider.get_tool_schemas = lambda: [{"name": "recorder_read", "description": "", "parameters": {}}]
    for hook in ("on_turn_start", "prefetch", "handle_tool_call", "on_memory_write", "on_pre_compress", "on_delegation"):
        monkeypatch.setattr(provider, hook, lambda *a, **kw: seen_at_call.append(list(provider.calls)) or "")
    monkeypatch.setattr(provider, "queue_prefetch", lambda *a, **kw: provider.calls.append(("queued", None)))
    mgr.add_provider(provider)
    started, gate, real = threading.Event(), threading.Event(), mm._scrub

    def held(text, **kw):
        if threading.current_thread().name.startswith("mem-redact"):
            started.set()
            gate.wait(5)
        return real(text, **kw)
    monkeypatch.setattr(mm, "_scrub", held)
    mgr.sync_all("it is Austin now", "noted", messages=_chat(1))
    mgr.queue_prefetch_all("it is Austin now")
    assert started.wait(5)
    threading.Timer(0.3, gate.set).start()
    threading.Event().wait(0.2)  # health: allow HX013 -- the user's pause is the input: it is what the queued work is owed
    _NEXT_TURN[call](mgr)
    mgr.shutdown_all()
    assert [name for name, _ in seen_at_call[0]] == ["sync", "queued"]


def test_a_provider_that_hangs_delays_one_turn_only(monkeypatch):
    mgr, provider, release = MemoryManager(), _Recorder(), threading.Event()
    monkeypatch.setattr(provider, "sync_turn", lambda *a, **kw: release.wait(10))
    monkeypatch.setattr(mm, "_CATCH_UP_CAP_S", 0.05)
    mgr.add_provider(provider)
    waits, real = [], mm.wait
    monkeypatch.setattr(mm, "wait", lambda futures, timeout=None: (waits.append(timeout), real(futures, timeout=timeout))[1])
    for _ in range(3):
        mgr.sync_all("a", "b", messages=_chat(1))
        mgr._handoff.scrubbed.result(5)
        mgr.on_turn_start(1, "next")
    release.set()
    assert mgr.flush_pending(5)
    assert len(waits) == 1 and waits[0] <= 0.05


def test_a_failed_scrub_hands_nothing_over(manager, monkeypatch):
    mgr, provider = manager

    def broken(text, **kw):
        raise ValueError("no scrub")
    monkeypatch.setattr(mm, "_scrub", broken)
    mgr.sync_all("a", "b", messages=_chat(1))
    assert mgr.flush_pending(5)
    assert provider.calls == []
