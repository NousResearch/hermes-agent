"""A full collection stops every thread of the gateway, so it waits while a reply is streaming, and the code the
first window loads leaves its scan. Neither may keep a dead reference cycle for good."""
import gc
import weakref
from types import SimpleNamespace

import pytest

from agent.stream_delivery import StreamDeliveryMixin
from hermes_cli import gc_pace, mem_trim


class _Node:
    me: object = None


def _dead_cycle(kept=None):
    """A reference to a dropped cycle; with *kept*, one that grew old first, so only a full collection finds it."""
    node = _Node()
    node.me = node
    if kept is not None:
        kept += _allocate(5_000)
    return weakref.ref(node)


def _allocate(count):
    """Long-lived containers, enough for the collector's own rules to ask for full collections."""
    return [[i] for i in range(count)]


@pytest.fixture
def pace(monkeypatch):
    """The gateway's pacing on a clock the test moves; yields ``(clock, full collections so far)``."""
    clock, full = SimpleNamespace(now=1000.0), []
    before = gc.get_threshold()

    def seen(phase, info):
        if phase == "start" and info["generation"] == 2:
            full.append(clock.now)

    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 10, 50.0))
    monkeypatch.setattr(gc_pace.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(gc_pace, "_last_streamed", float("-inf"))
    # The collector asks for a full run only once a quarter as many objects as survived the last one are new.
    # What earlier files loaded is set aside, or that quarter can be more than a test here allocates.
    gc.collect()
    gc.freeze()
    gc.collect()
    gc.set_threshold(200, 10, 10)
    assert gc_pace.defer_full_collections_while_streaming() is True
    assert gc_pace.defer_full_collections_while_streaming() is False, "installed twice"
    gc.callbacks.append(seen)
    try:
        yield clock, full
    finally:
        gc.callbacks.remove(seen)
        gc.callbacks.remove(gc_pace._pace)
        monkeypatch.setattr(gc_pace._pace, "streaming", (0, 0, 0))
        gc.set_threshold(*before)
        gc.unfreeze()


def test_a_full_collection_waits_for_a_pause_in_the_reply_and_then_frees_the_cycle(pace):
    clock, full = pace
    kept: list = []
    gone = _dead_cycle(kept)
    full.clear()

    gc_pace.note_streaming()
    kept += _allocate(150_000)
    assert full == [] and gone() is not None

    clock.now += gc_pace.STREAM_PAUSE_SECONDS
    kept += _allocate(100_000)
    assert full and gone() is None


def test_the_first_word_of_a_reply_already_holds_a_due_full_collection_back(pace):
    clock, full = pace
    kept: list = []
    gc_pace.note_streaming()
    full.clear()
    kept += _allocate(150_000)  # a full collection is due since long
    clock.now += gc_pace.STREAM_PAUSE_SECONDS
    while gc.get_threshold() != gc_pace._pace.normal:  # the young collection that sees the pause
        kept += _allocate(1)
    assert full == [], "the next one asks for it"

    gc_pace.note_streaming()  # and a new reply begins before that
    kept += _allocate(20_000)
    assert full == []


def test_a_reply_that_never_pauses_still_gets_its_full_collection(pace):
    _clock, full = pace
    kept: list = []
    gone = _dead_cycle(kept)
    gc_pace.note_streaming()
    full.clear()
    kept += _allocate(200 * 11 * (gc_pace.DEFERRED_FULL_AFTER + 20))
    assert full and gone() is None


@pytest.mark.parametrize("shown", [True, False])
def test_only_words_somebody_sees_count_as_streaming(monkeypatch, shown):
    """A subagent's reply or hidden reasoning is shown to nobody, so nothing has to wait for it."""
    marks = []
    monkeypatch.setattr("agent.stream_delivery.note_streaming", lambda: marks.append(1))

    class Agent(StreamDeliveryMixin):
        stream_delta_callback = reasoning_callback = staticmethod(lambda text: None) if shown else None
        _stream_reasoning_hooks_enabled = False

        def __getattr__(self, name):
            if name.startswith("__") or name in {"_stream_think_scrubber", "_stream_context_scrubber"}:
                raise AttributeError(name)

        def _strip_think_blocks(self, text):
            return text

        def _stream_writer_superseded(self):
            return False

        def _enqueue_stream_hook(self, *args, **kwargs):
            return None

        def _record_streamed_assistant_text(self, text):
            return None

    agent = Agent()
    agent._fire_stream_delta("word ")
    agent._fire_reasoning_delta("thought ")
    assert len(marks) == (2 if shown else 0)


@pytest.mark.parametrize("agent_began", [False, True])
def test_the_first_windows_code_is_frozen_once_and_never_beside_an_agent(monkeypatch, agent_began):
    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 10, 50.0))
    monkeypatch.setattr(mem_trim, "_agent_building_began", agent_began)
    monkeypatch.setattr(mem_trim, "_client_code_frozen", False)
    already_frozen = gc.get_freeze_count()  # the forked test runner freezes its own import heap
    try:
        gc.freeze()
        loaded, later = [object()], [object()]
        mem_trim.freeze_client_code()
        assert any(found is loaded for found in gc.get_objects()) is agent_began
        later = [object()]
        gone = _dead_cycle()
        mem_trim.freeze_client_code()  # the next window
        assert any(found is later for found in gc.get_objects())
        gc.collect()
        assert gone() is None
    finally:
        if not already_frozen:
            gc.unfreeze()


def test_a_window_that_connects_has_its_code_frozen(monkeypatch):
    from gateway.session_controls import AuthorityConnection

    calls = []
    monkeypatch.setattr(mem_trim, "freeze_client_code", lambda: calls.append(1))
    monkeypatch.setattr("gateway.session_local_migration.bind_native_transport", lambda *args: None)
    authority = SimpleNamespace(instance_id="i", profile_id="p", events={})
    AuthorityConnection(authority, object(), {"user_id": "u"})
    assert calls == [1]


def test_a_gateway_that_froze_its_boot_heap_paces_its_full_collections(monkeypatch):
    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 10, 50.0))
    already_frozen, before = gc.get_freeze_count(), gc.get_threshold()
    try:
        mem_trim.freeze_boot_heap(reason="test")
        assert gc_pace._pace in gc.callbacks
    finally:
        gc.callbacks.remove(gc_pace._pace)
        monkeypatch.setattr(gc_pace._pace, "streaming", (0, 0, 0))
        gc.set_threshold(*before)
        if not already_frozen:
            gc.unfreeze()
