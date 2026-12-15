"""web.search_allowance: one paid-search counter shared by a root run and its workers."""

import contextvars
import threading
import time

import pytest

import tools.web_result_cache as wrc
from tools import web_search_allowance as wsa
from tools.web_tools import _memoized_search


class _CountingProvider:
    """Stand-in vendor: records every paid request; 'empty' queries find nothing."""

    name = "stand-in"

    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def search(self, query, limit):
        with self._lock:
            self.calls.append(query)
        time.sleep(0.05)  # widen the race window
        web = [] if "empty" in query else [{"title": query, "url": "https://example.org/a", "description": "d"}]
        return {"success": True, "data": {"web": web}}


@pytest.fixture(autouse=True)
def _fresh_memo(monkeypatch):
    monkeypatch.setattr(wrc, "_web_config", dict)  # cache on, default TTL
    monkeypatch.setattr(wrc, "search_memo", wrc.SearchMemo())


def _race(queries):
    """Run each query on its own thread in a copy of the root context, released together."""
    provider, barrier, out = _CountingProvider(), threading.Barrier(len(queries)), {}

    def worker(i, q):
        barrier.wait()
        out[i] = _memoized_search(provider, q, 5)

    threads = [threading.Thread(target=contextvars.copy_context().run, args=(worker, i, q))
               for i, q in enumerate(queries)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return provider, [out[i] for i in range(len(queries))]


def test_two_workers_racing_for_the_last_slot_dispatch_once():
    allowance = wsa.begin_root_run(2)
    assert allowance is not None
    assert allowance.try_reserve()  # one paid search already spent by the parent
    provider, results = _race(["alpha", "beta"])

    assert len(provider.calls) == 1
    sent = [r for r in results if r["success"]]
    refused = [r for r in results if not r["success"]]
    assert len(sent) == 1 and len(refused) == 1
    assert refused[0]["allowance_exhausted"] is True and "NOT sent" in refused[0]["error"]
    assert allowance.snapshot() == {"paid_used": 2, "limit": 2, "remaining": 0, "cache_hits": 0}


def test_identical_requests_coalesce_and_exhaustion_differs_from_zero_results():
    allowance = wsa.begin_root_run(1)
    assert allowance is not None
    provider, results = _race(["empty topic", "empty topic", "empty topic"])

    assert provider.calls == ["empty topic"]  # one paid request served all three workers
    assert all(r["success"] and r["data"]["web"] == [] for r in results)
    assert "allowance_exhausted" not in results[0]
    assert allowance.snapshot()["cache_hits"] == 2

    refused = _memoized_search(provider, "another topic", 5)
    assert refused["success"] is False and refused["allowance_exhausted"] is True
    assert len(provider.calls) == 1

    wsa.begin_root_run(0)  # the next root turn with the setting off: unlimited, no annotation
    assert "search_allowance" not in _memoized_search(provider, "another topic", 5)
