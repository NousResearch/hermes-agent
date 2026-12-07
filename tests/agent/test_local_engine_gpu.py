"""make_room: other engines' loaded models are ejected least recently used first, only while memory is short."""

import logging
import threading
import time
from collections import OrderedDict

import pytest

from agent import local_engine_gpu as gpu
from agent.local_engine import EngineModel
from tests._fixtures.local_engine import FakeEngine
from tests.waiting import wait_until

MIB = 2**20


def _loaded(*ids):
    return [EngineModel(id=i, display_name=i, state="loaded") for i in ids]


class Gpu:
    """A fake GPU: ``free()`` reports free MiB; each engine's ``eject`` returns ``freed_mib`` to it."""

    def __init__(self, free_mib, freed_mib=1000):
        self.free_mib, self.freed_mib = free_mib, freed_mib
        self.reads = 0

    def free(self):
        self.reads += 1
        return self.free_mib

    def attach(self, engine):
        record = engine.eject

        def eject(model_id):
            out = record(model_id)
            self.free_mib += self.freed_mib
            return out

        engine.eject = eject
        return engine


@pytest.fixture(autouse=True)
def _fresh_use_order(monkeypatch):
    monkeypatch.setattr(gpu, "_last_used", OrderedDict())


@pytest.fixture
def two_engines(hermes_home, register_local_engine):
    a = register_local_engine(FakeEngine("aaa", models=_loaded("x", "x2")))
    b = register_local_engine(FakeEngine("bbb", models=_loaded("y")))
    return a, b


def test_ejects_least_recently_used_first(two_engines):
    a, b = two_engines
    fake = Gpu(free_mib=0)
    fake.attach(a), fake.attach(b)
    gpu.touch("aaa", "x")
    gpu.touch("bbb", "y")
    gpu.touch("aaa", "x2")  # a:x is now the oldest touched, then b:y, then a:x2
    ejected = gpu.make_room("requester", 3000, free_mib=fake.free)
    assert ejected == ["aaa:x", "bbb:y", "aaa:x2"]
    assert a.ejected == ["x", "x2"] and b.ejected == ["y"]


def test_a_touch_makes_a_model_the_newest(two_engines):
    a, b = two_engines
    fake = Gpu(free_mib=0)
    fake.attach(a), fake.attach(b)
    gpu.touch("aaa", "x")
    gpu.touch("bbb", "y")
    gpu.touch("aaa", "x")  # used again: b:y is now the oldest touched
    assert gpu.make_room("requester", 1000, free_mib=fake.free) == ["aaa:x2"]


def test_never_touched_models_go_before_touched_ones(two_engines):
    a, b = two_engines
    gpu.touch("aaa", "x")
    gpu.touch("aaa", "x2")
    fake = Gpu(free_mib=0)
    fake.attach(a), fake.attach(b)
    assert gpu.make_room("requester", 1000, free_mib=fake.free) == ["bbb:y"]


def test_stops_as_soon_as_enough_is_free_and_rereads_after_each_eject(two_engines):
    a, b = two_engines
    fake = Gpu(free_mib=500, freed_mib=600)
    fake.attach(a), fake.attach(b)
    gpu.touch("aaa", "x")
    gpu.touch("aaa", "x2")
    gpu.touch("bbb", "y")
    assert gpu.make_room("requester", 1000, free_mib=fake.free) == ["aaa:x"]
    assert b.ejected == [] and a.ejected == ["x"]
    assert fake.reads == 2  # before the first eject, and once more after it


def test_enough_free_already_ejects_nothing(two_engines):
    a, b = two_engines
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=5000).free) == []
    assert a.ejected == [] and b.ejected == []


def test_never_ejects_the_requesters_own_models(two_engines):
    a, b = two_engines
    fake = Gpu(free_mib=0)
    fake.attach(a), fake.attach(b)
    assert gpu.make_room("aaa", 10_000, free_mib=fake.free) == ["bbb:y"]
    assert a.ejected == []


def test_only_loaded_models_are_candidates_and_nothing_to_eject_skips_the_probe(hermes_home, register_local_engine):
    idle = [EngineModel(id="m", display_name="m", state="unloaded")]
    register_local_engine(FakeEngine("aaa", models=idle))
    fake = Gpu(free_mib=0)
    assert gpu.make_room("requester", 1000, free_mib=fake.free) == []
    assert fake.reads == 0


def test_share_gpu_off_in_config_ejects_nothing(hermes_home, register_local_engine):
    """Loaded through ``load_config`` so the shipped default and a user's override both reach the reader."""
    engine = register_local_engine(FakeEngine("aaa", models=_loaded("x")))
    assert gpu.share_gpu_mode() == "evict"  # DEFAULT_CONFIG ships evict
    hermes_home.write_config({"local_runtime": {"share_gpu": "off"}})
    assert gpu.share_gpu_mode() == "off"
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == []
    assert engine.ejected == []


@pytest.mark.parametrize("raw, expected", [
    (False, "off"), ("OFF", "off"), (" off ", "off"),
    ("evict", "evict"), (True, "evict"), (None, "evict"), ("sometimes", "evict"), (3, "evict"), ([], "evict"),
])
def test_share_gpu_mode_normalises(raw, expected):
    assert gpu.share_gpu_mode({"local_runtime": {"share_gpu": raw}}) == expected


def test_share_gpu_mode_without_the_section_is_evict():
    assert gpu.share_gpu_mode({}) == "evict"
    assert gpu.share_gpu_mode({"local_runtime": None}) == "evict"


def test_an_engine_whose_eject_raises_is_skipped_and_logged(two_engines, caplog):
    a, b = two_engines
    a.eject_error = RuntimeError("busy")
    fake = Gpu(free_mib=0)
    fake.attach(b)
    gpu.touch("aaa", "x")
    gpu.touch("aaa", "x2")
    gpu.touch("bbb", "y")
    with caplog.at_level(logging.WARNING, logger=gpu.logger.name):
        ejected = gpu.make_room("requester", 1000, free_mib=fake.free)
    assert ejected == ["bbb:y"]
    assert "aaa could not eject x" in caplog.text


def test_an_engine_whose_listing_raises_does_not_hide_the_others(two_engines):
    a, b = two_engines
    a.list_models = lambda: (_ for _ in ()).throw(RuntimeError("down"))
    fake = Gpu(free_mib=0)
    fake.attach(b)
    assert gpu.make_room("requester", 1000, free_mib=fake.free) == ["bbb:y"]


def test_use_order_is_bounded(monkeypatch):
    monkeypatch.setattr(gpu, "_MAX_TRACKED", 3)
    for i in range(5):
        gpu.touch("aaa", f"m{i}")
    assert list(gpu._last_used) == ["aaa:m2", "aaa:m3", "aaa:m4"]


def test_a_lock_held_elsewhere_makes_make_room_give_up(two_engines, monkeypatch, caplog):
    a, b = two_engines
    monkeypatch.setattr(gpu, "_LOCK_TIMEOUT_S", 0.05)
    held, release = threading.Event(), threading.Event()

    def hold():
        with gpu._lock:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(5)
        with caplog.at_level(logging.WARNING, logger=gpu.logger.name):
            assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == []
    finally:
        release.set()
        holder.join()
    assert "gave up waiting" in caplog.text
    assert a.ejected == [] and b.ejected == []
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free)  # the lock is usable again


def test_a_nested_make_room_returns_at_once(hermes_home, register_local_engine):
    inner = []
    engine = register_local_engine(FakeEngine("aaa", models=_loaded("x")))
    record = engine.eject

    def eject(model_id):
        inner.append(gpu.make_room("aaa", 1000, free_mib=Gpu(free_mib=0).free))
        return record(model_id)

    engine.eject = eject
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == ["aaa:x"]
    assert inner == [[]]
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == ["aaa:x"]  # flag was cleared


def test_concurrent_make_room_calls_never_overlap_while_ejecting(hermes_home, register_local_engine, monkeypatch):
    engine = register_local_engine(FakeEngine("aaa", models=_loaded("x")))
    record = engine.eject
    counter_lock = threading.Lock()
    inside = peak = acquires = 0
    first_inside = threading.Event()
    release_first = threading.Event()

    class CountingLock:
        """The module lock, plus a count of the calls that tried to take it."""

        def __init__(self, real):
            self.real = real

        def acquire(self, *args, **kwargs):
            nonlocal acquires
            with counter_lock:
                acquires += 1
            return self.real.acquire(*args, **kwargs)

        def release(self):
            self.real.release()

    monkeypatch.setattr(gpu, "_lock", CountingLock(gpu._lock))

    def eject(model_id):
        nonlocal inside, peak
        with counter_lock:
            inside += 1
            peak = max(peak, inside)
        try:
            first_inside.set()
            # Held mid-eject until the other call has tried to enter (or entered, if the lock is gone).
            release_first.wait(10)
            return record(model_id)
        finally:
            with counter_lock:
                inside -= 1

    engine.eject = eject

    def call():
        gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    assert first_inside.wait(10)
    try:
        wait_until(lambda: acquires >= 2 or peak > 1, what="the second make_room call to try to enter")
    finally:
        release_first.set()
        for t in threads:
            t.join(10)
    assert peak == 1 and engine.ejected == ["x", "x"]


def test_an_unavailable_engine_is_not_listed(hermes_home, register_local_engine):
    engine = register_local_engine(FakeEngine("aaa", models=_loaded("x")))
    engine.is_available = lambda: False
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == []
    assert engine.list_calls == 0


def test_an_engine_whose_availability_raises_is_skipped(hermes_home, register_local_engine):
    engine = register_local_engine(FakeEngine("aaa", models=_loaded("x")))
    engine.is_available = lambda: (_ for _ in ()).throw(RuntimeError("probe"))
    assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == []


def test_touch_with_an_empty_model_id_is_ignored():
    gpu.touch("llamacpp", "")
    assert list(gpu._last_used) == []


def test_an_engine_whose_eject_hangs_is_skipped(two_engines, monkeypatch, caplog):
    a, b = two_engines
    monkeypatch.setattr(gpu, "EJECT_TIMEOUT_S", 0.05)
    fake = Gpu(free_mib=0)
    fake.attach(b)
    release = threading.Event()
    a.eject = lambda model_id: release.wait(10)
    gpu.touch("bbb", "y")  # a's models were never touched, so they go first
    try:
        with caplog.at_level(logging.WARNING, logger=gpu.logger.name):
            assert gpu.make_room("requester", 1000, free_mib=fake.free) == ["bbb:y"]
    finally:
        release.set()
    assert "could not eject" in caplog.text


def test_an_engine_whose_listing_hangs_does_not_hide_the_others(two_engines, monkeypatch):
    a, _b = two_engines
    monkeypatch.setattr(gpu, "QUICK_CALL_TIMEOUT_S", 0.05)
    release = threading.Event()
    a.list_models = lambda: release.wait(10)
    started = time.monotonic()
    try:
        assert gpu.make_room("requester", 1000, free_mib=Gpu(free_mib=0).free) == ["bbb:y"]
    finally:
        release.set()
    assert time.monotonic() - started < 5  # stopped waiting at the deadline, not when the plugin returned
