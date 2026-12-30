"""Per-turn ``chat_voice_mode`` delivery to memory plugins: the flag stashed from the
pre-consumption voice-turn signal (``agent._voice_turn_pending``) at the turn's admission
boundary, forwarded to memory providers whose hooks explicitly declare the keyword (the
Mnemosyne receiving seam) and never to bare-``**kwargs`` or undeclared providers.
Also carries the surviving controls that used to live beside the removed voice-skip
path: the per-provider provenance trace and the per-admission ``injected_recall`` sync
confirmation (NAMED-Mnemosyne contract). Synthetic doubles only — no real provider, no
ledger, no network, no user data.
"""

import threading
from unittest.mock import MagicMock

import pytest


def _set_config(monkeypatch, cfg):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)


# ── (a) the admission-boundary stash ────────────────────────────────────────


def test_voice_pending_stashes_the_flag_before_consumption():
    from tests.agent.test_turn_context import _FakeAgent, _build

    agent = _FakeAgent()
    agent._voice_turn_pending = True
    _build(agent, user_message="what did we decide about the deploy pipeline?")
    assert agent._turn_chat_voice_mode is True
    # The stash does NOT consume the one-turn marker: begin_voice_turn_route owns it later.
    assert agent._voice_turn_pending is True


def test_text_turn_stashes_false():
    from tests.agent.test_turn_context import _FakeAgent, _build

    agent = _FakeAgent()
    agent._voice_turn_pending = False
    _build(agent, user_message="what did we decide about the deploy pipeline?")
    assert agent._turn_chat_voice_mode is False


def test_absent_voice_signal_stashes_false():
    from tests.agent.test_turn_context import _FakeAgent, _build

    agent = _FakeAgent()  # no _voice_turn_pending at all
    _build(agent, user_message="hello")
    assert agent._turn_chat_voice_mode is False


# ── (b) provider delivery: explicit declaration only ────────────────────────


class _DeclaringProvider:
    """A memory provider whose prefetch/queue_prefetch explicitly declare the keyword
    (the Mnemosyne receiving seam)."""

    name = "mnemosyne"

    def __init__(self, recall="mnem recall"):
        self._recall = recall
        self.prefetch_calls: list = []
        self.queue_calls: list = []

    def get_tool_schemas(self):
        return []

    def prefetch(self, query, *, session_id="", chat_voice_mode=False):
        self.prefetch_calls.append((query, chat_voice_mode))
        return self._recall

    def queue_prefetch(self, query, *, session_id="", chat_voice_mode=False):
        self.queue_calls.append((query, chat_voice_mode))

    def on_turn_start(self, turn_number, message, **kwargs):
        pass

    def sync_turn(self, user, assistant, *, session_id="", injected_recall=None):
        pass


class _KwargsProvider:
    """A provider taking any ``**kwargs`` but never declaring the keyword: the catch-all
    route does not prove it honours the flag — nothing new may arrive."""

    name = "honcho"

    def __init__(self):
        self.prefetch_calls: list = []
        self.queue_calls: list = []

    def get_tool_schemas(self):
        return []

    def prefetch(self, query, *, session_id="", **kwargs):
        self.prefetch_calls.append((query, kwargs))
        return "kwarg recall"

    def queue_prefetch(self, query, *, session_id="", **kwargs):
        self.queue_calls.append((query, kwargs))


class _PlainProvider:
    """The builtin slot: no declaration anywhere — must stay exactly unchanged."""

    name = "builtin"

    def __init__(self):
        self.prefetch_calls: list = []
        self.syncs: list = []

    def get_tool_schemas(self):
        return []

    def prefetch(self, query, *, session_id=""):
        self.prefetch_calls.append(query)
        return "plain recall"

    def sync_turn(self, user, assistant, *, session_id=""):
        self.syncs.append((user, assistant))


@pytest.fixture
def manager(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})  # add_provider's spill/config read
    mgr = MemoryManager()
    decl, plain = _DeclaringProvider(), _PlainProvider()
    mgr.add_provider(decl)
    mgr.add_provider(plain)
    return mgr, decl, plain


QUERY = "what did we decide about the deploy pipeline?"


def test_prefetch_delivers_the_flag_to_declaring_provider(manager):
    mgr, decl, plain = manager
    result = mgr.prefetch_all(QUERY, session_id="s", chat_voice_mode=True)
    assert decl.prefetch_calls == [(QUERY, True)]
    assert plain.prefetch_calls == [QUERY]  # the builtin slot never sees the keyword
    assert result == "mnem recall\n\nplain recall"


def test_prefetch_delivers_false_for_a_text_turn(manager):
    mgr, decl, _ = manager
    mgr.prefetch_all(QUERY, session_id="s")
    assert decl.prefetch_calls == [(QUERY, False)]


def test_queue_prefetch_delivers_the_flag_to_declaring_provider(manager):
    mgr, decl, plain = manager
    mgr.queue_prefetch_all(QUERY, session_id="s", chat_voice_mode=True)
    assert mgr.flush_pending(timeout=5)
    assert decl.queue_calls == [(QUERY, True)]


def test_kwargs_provider_never_receives_the_keyword(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    kw = _KwargsProvider()
    mgr.add_provider(kw)

    assert mgr.prefetch_all(QUERY, session_id="s", chat_voice_mode=True) == "kwarg recall"
    assert kw.prefetch_calls == [(QUERY, {})]  # the catch-all stays empty
    mgr.queue_prefetch_all(QUERY, session_id="s", chat_voice_mode=True)
    assert mgr.flush_pending(timeout=5)
    assert kw.queue_calls == [(QUERY, {})]


# ── (c) the turn-context and end-of-turn bindings ───────────────────────────


def _turn_agent(flag):
    agent = MagicMock()
    agent._turn_chat_voice_mode = flag
    agent.session_id = "sess-1"
    agent._user_turn_count = 2
    agent.model = "m1"
    agent._memory_manager = MagicMock()
    agent._memory_manager.prefetch_all.return_value = "recall text"
    return agent


def test_memory_turn_start_forwards_the_stashed_flag_to_prefetch_only():
    from agent.turn_context import _memory_turn_start_and_prefetch

    agent = _turn_agent(True)
    merged, own = _memory_turn_start_and_prefetch(agent, QUERY, None, "")
    # The tick keeps its legacy shape: no chat_voice_mode there.
    assert "chat_voice_mode" not in agent._memory_manager.on_turn_start.call_args.kwargs
    assert agent._memory_manager.prefetch_all.call_args.kwargs["chat_voice_mode"] is True
    assert merged == "recall text"
    assert own == ""  # a mocked manager fills no provenance


def test_memory_turn_start_forwards_false_for_a_text_turn():
    from agent.turn_context import _memory_turn_start_and_prefetch

    agent = _turn_agent(False)
    _memory_turn_start_and_prefetch(agent, QUERY, None, "")
    assert agent._memory_manager.prefetch_all.call_args.kwargs["chat_voice_mode"] is False


def _sync_agent(**stashed):
    from run_agent import AIAgent

    agent = AIAgent.__new__(AIAgent)
    agent._memory_manager = MagicMock()
    agent.session_id = "sess-1"
    for name, value in stashed.items():
        setattr(agent, name, value)
    return agent


def test_end_of_turn_forwards_the_flag_and_confirmation():
    agent = _sync_agent(_turn_author=None, _turn_chat_voice_mode=True, _turn_injected_recall="")
    agent._sync_external_memory_for_turn(
        original_user_message=QUERY, final_response="hi there", interrupted=False, messages=None)
    assert agent._memory_manager.sync_all.call_args.kwargs["injected_recall"] == ""
    assert agent._memory_manager.queue_prefetch_all.call_args.kwargs["chat_voice_mode"] is True


def test_end_of_turn_without_stashed_state_stays_legacy():
    agent = _sync_agent(_turn_author=None)
    agent._sync_external_memory_for_turn(
        original_user_message=QUERY, final_response="hi there", interrupted=False, messages=None)
    # No confirmation forwarded at all (an older turn flow): the provider's legacy stripping.
    assert "injected_recall" not in agent._memory_manager.sync_all.call_args.kwargs
    assert agent._memory_manager.queue_prefetch_all.call_args.kwargs["chat_voice_mode"] is False


# ── (d) the actual path: admission-boundary stash -> real manager -> provider ─


def _real_manager_agent(monkeypatch, mnem=None):
    from agent.memory_manager import MemoryManager
    from tests.agent.test_turn_context import _FakeAgent

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    mnem = mnem if mnem is not None else _DeclaringProvider()
    plain = _PlainProvider()
    mgr.add_provider(mnem)
    mgr.add_provider(plain)
    agent = _FakeAgent()
    agent._memory_manager = mgr
    agent._emit_status = MagicMock()
    return agent, mgr, mnem, plain


def test_actual_path_voice_turn_delivers_the_flag_to_the_provider(monkeypatch):
    from tests.agent.test_turn_context import _build

    agent, _mgr, mnem, _plain = _real_manager_agent(monkeypatch)
    agent._voice_turn_pending = True
    ctx = _build(agent, user_message=QUERY)

    assert agent._turn_chat_voice_mode is True
    assert mnem.prefetch_calls == [(QUERY, True)]  # the flag rode to the declaring provider
    assert ctx.ext_prefetch_cache == "mnem recall\n\nplain recall"


def test_actual_path_text_turn_delivers_false(monkeypatch):
    from tests.agent.test_turn_context import _build

    agent, _mgr, mnem, _plain = _real_manager_agent(monkeypatch)
    ctx = _build(agent, user_message=QUERY)

    assert agent._turn_chat_voice_mode is False
    assert mnem.prefetch_calls == [(QUERY, False)]


# ── (e) carried over: the per-provider provenance trace ─────────────────────


def test_provenance_traces_each_provider_and_keeps_the_merge_byte_identical(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    mnem, plain = _DeclaringProvider(), _PlainProvider()
    mgr.add_provider(mnem)
    mgr.add_provider(plain)

    provenance: dict = {}
    merged = mgr.prefetch_all(QUERY, session_id="s", provenance=provenance)
    assert merged == "mnem recall\n\nplain recall"  # the merged prompt text, unchanged
    assert provenance == {"mnemosyne": "mnem recall", "builtin": "plain recall"}


def test_provenance_is_empty_for_a_failed_provider(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()

    class _RaisingNamed:
        name = "mnemosyne"

        def get_tool_schemas(self):
            return []

        def prefetch(self, query, *, session_id="", chat_voice_mode=False):
            raise RuntimeError("backend down")

    plain = _PlainProvider()
    mgr.add_provider(_RaisingNamed())
    mgr.add_provider(plain)

    provenance: dict = {}
    merged = mgr.prefetch_all(QUERY, session_id="s", provenance=provenance)
    assert merged == "plain recall"
    assert provenance.get("mnemosyne", "") == ""  # a failed call contributed nothing


def test_provenance_is_empty_for_a_timed_out_provider_and_a_late_result_never_lands(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    release = threading.Event()

    class _HangingNamed:
        name = "mnemosyne"

        def get_tool_schemas(self):
            return []

        def prefetch(self, query, *, session_id="", chat_voice_mode=False):
            release.wait(5)  # the stand-in hangs until teardown sets it
            return "late recall"

    mgr = MemoryManager(external_prefetch_timeout=0.05)
    hanging, plain = _HangingNamed(), _PlainProvider()
    mgr.add_provider(hanging)
    mgr.add_provider(plain)
    try:
        provenance: dict = {}
        merged = mgr.prefetch_all(QUERY, session_id="s", provenance=provenance)
        assert merged == "plain recall"
        assert provenance.get("mnemosyne", "") == ""  # the timed-out call contributed nothing
    finally:
        release.set()  # the still-running call completes into a discarded result box


# ── (f) carried over: the injected_recall sync confirmation ──────────────────


class _ConfirmingProvider:
    """The exact registered Mnemosyne identity whose ``sync_turn`` explicitly declares the
    ``injected_recall`` confirmation keyword."""

    name = "mnemosyne"

    def __init__(self):
        self.syncs: list = []

    def get_tool_schemas(self):
        return []

    def sync_turn(self, user, assistant, *, session_id="", injected_recall=None):
        self.syncs.append(injected_recall)


class _UnrelatedDeclaringSync:
    """A separately configured provider that happens to explicitly declare
    ``injected_recall`` on ``sync_turn``. Not the named Mnemosyne: never receives it."""

    name = "honcho"

    def __init__(self):
        self.syncs: list = []

    def get_tool_schemas(self):
        return []

    def sync_turn(self, user, assistant, *, session_id="", injected_recall=None):
        self.syncs.append(injected_recall)


class _KwargsSyncProvider:
    """A builtin-slot double whose ``sync_turn`` takes any ``**kwargs``: the legacy
    optional route (messages/turn_author) still applies, but the new keyword must
    never arrive — not even through the catch-all."""

    name = "builtin"

    def __init__(self):
        self.syncs: list = []

    def get_tool_schemas(self):
        return []

    def sync_turn(self, user, assistant, **kwargs):
        self.syncs.append(kwargs)


class _OldMnemosyneSync:
    """An old mnemosyne-shaped consumer: the exact registered name, but ``sync_turn``
    declares neither the keyword nor ``**kwargs`` — it stays legacy."""

    name = "mnemosyne"

    def __init__(self):
        self.syncs: list = []

    def get_tool_schemas(self):
        return []

    def sync_turn(self, user, assistant, *, session_id=""):
        self.syncs.append((user, assistant, session_id))


class _KwargsNamedMnemosyne:
    """The exact registered name whose ``sync_turn`` takes any ``**kwargs`` but never
    explicitly declares the keyword: name alone is no licence — omission."""

    name = "mnemosyne"

    def __init__(self):
        self.syncs: list = []

    def get_tool_schemas(self):
        return []

    def sync_turn(self, user, assistant, **kwargs):
        self.syncs.append(kwargs)


def test_sync_forwards_the_confirmation_only_to_accepting_providers(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    declaring, plain = _ConfirmingProvider(), _PlainProvider()
    mgr.add_provider(declaring)
    mgr.add_provider(plain)
    mgr.sync_all("u", "a", session_id="s", injected_recall="injected text")
    mgr.sync_all("u", "a", session_id="s", injected_recall="")
    assert mgr.flush_pending(timeout=5)
    # "" is a confirmation (nothing injected) and IS forwarded; the plain provider's
    # sync_turn accepts neither keyword and stays exactly as before.
    assert declaring.syncs == ["injected text", ""]
    assert plain.syncs == [("u", "a"), ("u", "a")]


def test_sync_without_confirmation_forwards_nothing_new(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    declaring = _ConfirmingProvider()
    mgr.add_provider(declaring)
    mgr.sync_all("u", "a", session_id="s")
    assert mgr.flush_pending(timeout=5)
    assert declaring.syncs == [None]  # the keyword's default — the manager forwarded nothing


def test_unrelated_named_declaring_sync_never_receives_the_keyword(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    unrelated = _UnrelatedDeclaringSync()
    mgr.add_provider(unrelated)

    mgr.sync_all("u", "a", session_id="s", injected_recall="")
    mgr.sync_all("u", "a", session_id="s", injected_recall="declared recall")
    assert mgr.flush_pending(timeout=5)
    assert unrelated.syncs == [None, None]  # omission: the legacy default


def test_unrelated_builtin_kwargs_sync_never_receives_the_keyword(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    mnem, kw = _ConfirmingProvider(), _KwargsSyncProvider()
    mgr.add_provider(mnem)
    mgr.add_provider(kw)

    confirmation = "declared recall"
    mgr.sync_all("u", "a", session_id="s", injected_recall=confirmation)
    assert mgr.flush_pending(timeout=5)
    assert mnem.syncs == [confirmation]        # the named contract still receives it
    assert kw.syncs == [{"session_id": "s"}]   # no injected_recall in the catch-all


def test_legacy_optional_kwargs_handling_is_unchanged(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    kw = _KwargsSyncProvider()
    mgr.add_provider(kw)

    messages = [{"role": "user", "content": "u"}]
    author = {"author_id": "u1"}
    mgr.sync_all("u", "a", session_id="s", messages=messages, turn_author=author)
    mgr.sync_all("u", "a", session_id="s")
    assert mgr.flush_pending(timeout=5)
    assert kw.syncs == [{"session_id": "s", "messages": messages, "turn_author": author},
                        {"session_id": "s"}]


def test_old_undeclaring_mnemosyne_shape_stays_legacy(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    old = _OldMnemosyneSync()
    mgr.add_provider(old)
    mgr.sync_all("u", "a", session_id="s", injected_recall="declared recall")
    assert mgr.flush_pending(timeout=5)
    assert old.syncs == [("u", "a", "s")]  # legacy shape, nothing new forwarded


def test_named_mnemosyne_without_declaration_stays_legacy(monkeypatch):
    from agent.memory_manager import MemoryManager

    _set_config(monkeypatch, {})
    mgr = MemoryManager()
    named = _KwargsNamedMnemosyne()
    mgr.add_provider(named)
    mgr.sync_all("u", "a", session_id="s", injected_recall="")
    assert mgr.flush_pending(timeout=5)
    assert named.syncs == [{"session_id": "s"}]