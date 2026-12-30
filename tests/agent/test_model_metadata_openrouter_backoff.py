"""A failed OpenRouter catalog fetch backs off instead of retrying on every call.

Pricing reaches ``fetch_model_metadata`` on every API call (and context resolution at agent
creation), so while openrouter.ai is unreachable — offline, firewalled, an outage — each call used
to wait out its own connect/DNS timeout before falling back to the stale cache or ``{}``.
"""
import json
import os
import threading
import time
from unittest.mock import MagicMock

import pytest

import agent.model_metadata as mm

STALE = {"stale/model": {"context_length": 50000, "name": "Stale", "pricing": {}}}


class _Clock:
    """``agent.model_metadata.time`` with settable wall and monotonic clocks."""

    def __init__(self):
        self.wall, self.mono = time.time(), 1000.0

    def time(self):
        return self.wall

    def monotonic(self):
        return self.mono

    def advance(self, seconds):
        self.wall += seconds
        self.mono += seconds

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def clock(tmp_path, monkeypatch):
    """Empty OpenRouter catalog state, the disk cache under ``tmp_path`` and settable clocks."""
    monkeypatch.setattr(mm, "_model_metadata_cache", {})
    monkeypatch.setattr(mm, "_model_metadata_cache_time", 0)
    monkeypatch.setattr(mm, "_model_metadata_retry_after", 0)
    monkeypatch.setattr(mm, "_get_model_metadata_cache_path", lambda: tmp_path / "openrouter_model_metadata.json")
    fake = _Clock()
    monkeypatch.setattr(mm, "time", fake)
    return fake


def _live_response():
    response = MagicMock()
    response.json.return_value = {"data": [{"id": "live/model", "context_length": 67890, "name": "Live"}]}
    return response


def _unreachable(monkeypatch):
    get = MagicMock(side_effect=OSError("openrouter.ai unreachable"))
    monkeypatch.setattr(mm.model_metadata_http, "get", get)
    return get


@pytest.mark.parametrize("held", [{}, STALE], ids=["no-cache", "stale-disk-cache"])
def test_failed_fetch_holds_off_the_network_until_the_retry_window(clock, monkeypatch, held):
    if held:
        path = mm._get_model_metadata_cache_path()
        path.write_text(json.dumps(held), encoding="utf-8")
        old = clock.wall - mm._MODEL_CACHE_TTL - 60
        os.utime(path, (old, old))
    get = _unreachable(monkeypatch)

    assert mm.fetch_model_metadata() == held
    assert mm.fetch_model_metadata() == held
    assert get.call_count == 1
    assert mm.fetch_model_metadata(force_refresh=True) == held  # an explicit refresh still goes out
    assert get.call_count == 2

    clock.advance(mm._MODEL_METADATA_RETRY_DELAY + 1)
    get.side_effect, get.return_value = None, _live_response()
    assert "live/model" in mm.fetch_model_metadata()
    assert mm._model_metadata_retry_after == 0  # a success clears the back-off
    assert "live/model" in mm.fetch_model_metadata()  # and the fresh cache answers
    assert get.call_count == 3


def test_retry_in_flight_serves_the_held_cache_to_other_callers(clock, monkeypatch):
    """Gateway threads arriving while the post-failure retry still waits on the network get the
    held cache instead of each opening their own request."""
    in_flight, release = threading.Event(), threading.Event()
    calls = []

    def get(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("openrouter.ai unreachable")
        in_flight.set()
        assert release.wait(timeout=5)
        return _live_response()

    monkeypatch.setattr(mm.model_metadata_http, "get", get)
    assert mm.fetch_model_metadata() == {}
    clock.advance(mm._MODEL_METADATA_RETRY_DELAY + 1)
    retry = threading.Thread(target=mm.fetch_model_metadata)
    retry.start()
    try:
        assert in_flight.wait(timeout=5)
        assert mm.fetch_model_metadata() == {}
    finally:
        release.set()
        retry.join(timeout=5)
    assert len(calls) == 2
    assert "live/model" in mm.fetch_model_metadata()


def test_a_fresh_catalog_on_disk_ends_the_back_off(clock, monkeypatch):
    """Another process (the gateway, a CLI) that fetches the catalog while this one backs off writes
    it to disk; the next call here serves it without a request of its own."""
    get = _unreachable(monkeypatch)
    assert mm.fetch_model_metadata() == {}

    path = mm._get_model_metadata_cache_path()
    path.write_text(json.dumps({"sibling/model": {"context_length": 1234, "name": "Sibling", "pricing": {}}}),
                    encoding="utf-8")
    os.utime(path, (clock.wall, clock.wall))

    assert "sibling/model" in mm.fetch_model_metadata()
    assert get.call_count == 1


def test_a_wall_clock_step_back_does_not_stretch_the_back_off(clock, monkeypatch):
    get = _unreachable(monkeypatch)
    assert mm.fetch_model_metadata() == {}

    clock.wall -= 3600  # an NTP correction or a restored VM snapshot
    clock.mono += mm._MODEL_METADATA_RETRY_DELAY + 1
    get.side_effect, get.return_value = None, _live_response()
    assert "live/model" in mm.fetch_model_metadata()
    assert get.call_count == 2


def _write_stale_disk_cache(clock):
    path = mm._get_model_metadata_cache_path()
    path.write_text(json.dumps(STALE), encoding="utf-8")
    old = clock.wall - mm._MODEL_CACHE_TTL - 60
    os.utime(path, (old, old))


def test_a_caller_during_the_fallback_read_gets_the_stale_catalog(clock, monkeypatch):
    """A gateway thread that arrives while the failed fetch still reads the stale disk catalog is
    served that catalog (as on main), not the empty cache the back-off would otherwise hold."""
    _write_stale_disk_cache(clock)
    _unreachable(monkeypatch)
    load = mm._load_model_metadata_disk_cache
    seen_by_other_caller = []

    def load_while_another_caller_arrives():
        if not seen_by_other_caller:
            seen_by_other_caller.append(None)
            seen_by_other_caller[0] = mm.fetch_model_metadata()
        return load()

    monkeypatch.setattr(mm, "_load_model_metadata_disk_cache", load_while_another_caller_arrives)
    assert mm.fetch_model_metadata() == STALE
    assert seen_by_other_caller == [STALE]


def test_a_stale_catalog_saved_during_the_back_off_is_served(clock, monkeypatch):
    """A failure with nothing held, then a sibling process saves a catalog that is already past
    its TTL: the back-off serves it from disk instead of ``{}``, still without a request."""
    get = _unreachable(monkeypatch)
    assert mm.fetch_model_metadata() == {}

    _write_stale_disk_cache(clock)
    assert mm.fetch_model_metadata() == STALE
    assert get.call_count == 1


def test_a_fresh_fetch_during_the_fallback_read_is_not_masked(clock, monkeypatch):
    """A caller in the back-off reads the stale disk catalog while another caller's refresh
    succeeds. Whichever catalog lands in memory, the stale one is marked expired, so the next
    call serves the fresh catalog the refresh saved instead of the stale one for an hour."""
    _write_stale_disk_cache(clock)
    get = _unreachable(monkeypatch)
    assert mm.fetch_model_metadata() == STALE
    mm._model_metadata_cache, mm._model_metadata_cache_time = {}, 0  # memory lost, back-off still on

    load = mm._load_model_metadata_disk_cache
    refreshed = []

    def load_while_a_refresh_succeeds():
        held = load()
        if not refreshed:
            refreshed.append(True)
            get.side_effect, get.return_value = None, _live_response()
            assert "live/model" in mm.fetch_model_metadata(force_refresh=True)
        return held

    monkeypatch.setattr(mm, "_load_model_metadata_disk_cache", load_while_a_refresh_succeeds)
    mm.fetch_model_metadata()
    monkeypatch.setattr(mm, "_load_model_metadata_disk_cache", load)
    clock.advance(1)  # the refresh stamped its disk file with the real clock
    assert "live/model" in mm.fetch_model_metadata()
    assert get.call_count == 2
