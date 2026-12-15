"""web.search_allowance: one paid-search counter shared by a root run and its workers."""

import contextvars
import threading
import weakref
from collections import OrderedDict

import pytest

import agent.transports.codex as codex_mod
import tools.web_result_cache as wrc
from hermes_constants import get_hermes_home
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
        web = [] if "empty" in query else [{"title": query, "url": "https://example.org/a", "description": "d"}]
        return {"success": True, "data": {"web": web}}


@pytest.fixture(autouse=True)
def _fresh_memo(monkeypatch):
    monkeypatch.setattr(wrc, "_web_config", dict)  # cache on, default TTL
    monkeypatch.setattr(wrc, "search_memo", wrc.SearchMemo())
    for registry in ("_BY_SESSION", "_BY_SUBAGENT"):
        monkeypatch.setattr(wsa, registry, OrderedDict())
    monkeypatch.setattr(wsa, "_BY_CHILD", weakref.WeakKeyDictionary())
    token = wsa._CURRENT.set(None)  # tests share one thread: never inherit the previous test's allowance
    yield
    wsa._CURRENT.reset(token)


def _set_allowance_in_config(limit):
    (get_hermes_home() / "config.yaml").write_text(f"web:\n  search_allowance: {limit}\n", encoding="utf-8")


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


class _Child:
    """A delegated child agent as the runner sees it: only its identity matters here."""


def test_config_allowance_spans_automatic_turns_and_resumed_children():
    """Read from config.yaml; only a user message refills it, automatic turns and resumed children spend it."""
    _set_allowance_in_config(1)
    provider = _CountingProvider()

    first = wsa.open_turn(display_kind=None, session_id="root-sid")
    assert first is not None and first.limit == 1
    child = _Child()
    with wsa.child_scope(child, "sub-1", rebuilt=False):  # spawned during the user's turn
        assert wsa.open_turn(display_kind=None, session_id="child-sid") is first
        assert _memoized_search(provider, "alpha", 5)["success"]

    # A background delegation result wakes the root agent: same allowance, no refill.
    woke = wsa.open_turn(display_kind="async_delegation_complete", session_id="root-sid")
    assert woke is first and _memoized_search(provider, "beta", 5)["allowance_exhausted"]

    # An auto-resumed child is rebuilt in the watcher's empty context and keeps its delegation's counter.
    def resumed(sub_id):
        with wsa.child_scope(_Child(), sub_id, rebuilt=True):
            wsa.open_turn(display_kind=None, session_id="child-sid")
            return _memoized_search(provider, "gamma", 5)

    assert contextvars.Context().run(resumed, "sub-1")["allowance_exhausted"]
    orphan = contextvars.Context().run(resumed, "gone-after-restart")
    assert orphan["allowance_exhausted"] and "no longer available" in orphan["error"]
    assert provider.calls == ["alpha"]

    # The user's next message opens a fresh allowance.
    wsa.open_turn(display_kind=None, session_id="root-sid")
    assert _memoized_search(provider, "beta", 5)["success"] and provider.calls == ["alpha", "beta"]


def test_child_of_uncapped_parent_keeps_one_allowance_for_its_whole_delegation(monkeypatch):
    """Its own profile's allowance opens once: the output_schema retry, an automatic resume and an evicted
    subagent id never refill it, and an unrelated delegation never shares it."""
    _set_allowance_in_config(0)
    wsa.open_turn(display_kind=None, session_id="parent-sid")  # the parent runs uncapped
    _set_allowance_in_config(1)  # the child's profile: one paid search
    provider, child = _CountingProvider(), _Child()

    def turn(agent, sub_id, query, *, rebuilt):
        with wsa.child_scope(agent, sub_id, rebuilt=rebuilt):
            wsa.open_turn(display_kind=None, session_id="child-sid")
            return _memoized_search(provider, query, 5)

    assert contextvars.copy_context().run(turn, child, "sub-1", "alpha", rebuilt=False)["success"]
    retry = contextvars.copy_context().run(turn, child, None, "beta", rebuilt=True)  # output_schema retry
    resumed = contextvars.Context().run(turn, _Child(), "sub-1", "gamma", rebuilt=True)  # auto-resume
    assert retry["allowance_exhausted"] and resumed["allowance_exhausted"]
    assert contextvars.copy_context().run(turn, _Child(), "sub-2", "delta", rebuilt=False)["success"]

    monkeypatch.setattr(wsa, "_BY_SESSION_CAP", 1)  # sub-1 ages out of the registry
    contextvars.copy_context().run(turn, _Child(), "sub-3", "epsilon", rebuilt=False)
    evicted = contextvars.Context().run(turn, _Child(), "sub-1", "zeta", rebuilt=True)
    assert evicted["allowance_exhausted"] and "no longer available" in evicted["error"]
    assert provider.calls == ["alpha", "delta", "epsilon"]


def test_child_in_another_profile_spends_the_parent_allowance_whatever_its_own_setting(tmp_path, monkeypatch):
    """A delegated profile's own web.search_allowance never resets or replaces the parent's counter."""
    from agent.subagents.routes import delegated_profile_scope

    _set_allowance_in_config(1)  # parent profile: one paid search per message
    child_home = tmp_path / "child-profile"
    child_home.mkdir()
    (child_home / "config.yaml").write_text("web:\n  search_allowance: 0\n", encoding="utf-8")
    provider = _CountingProvider()
    monkeypatch.setattr(codex_mod, "_xai_prefers_native_web_search", lambda: True)
    client_tool = [{"type": "function", "name": "web_search", "parameters": {}}]

    def child_turn(query, sub_id="sub-a", rebuilt=False):
        with delegated_profile_scope(child_home), wsa.child_scope(_Child(), sub_id, rebuilt=rebuilt):
            wsa.open_turn(display_kind=None, session_id="child")
            wire = codex_mod._alias_wire_tools(list(client_tool), {}, True, False)[0]
            return _memoized_search(provider, query, 5), wire

    parent = wsa.open_turn(display_kind=None, session_id="parent-sid")
    assert parent is not None and _memoized_search(provider, "alpha", 5)["success"]
    # Live delegation (copied context) and its auto-resume (empty context) both hit the spent allowance,
    # and the native-search route keeps the metered client tool.
    for run, rebuilt in ((contextvars.copy_context().run, False), (contextvars.Context().run, True)):
        refused, wire = run(child_turn, "beta", rebuilt=rebuilt)
        assert refused["allowance_exhausted"] and [t["name"] for t in wire] == [codex_mod._XAI_CLIENT_WEB_SEARCH_ALIAS]
    assert provider.calls == ["alpha"] and parent.refused == 2

    # Control: a parent that ran uncapped leaves the child on its own (off) setting.
    _set_allowance_in_config(0)
    wsa.open_turn(display_kind=None, session_id="other-sid")
    _set_allowance_in_config(1)
    free, wire = contextvars.copy_context().run(child_turn, "gamma", "sub-b")
    assert free["success"] and "search_allowance" not in free and wire == [{"type": "web_search"}]


def test_set_allowance_keeps_native_search_routes_on_the_metered_client_tool(monkeypatch):
    monkeypatch.setattr(codex_mod, "_xai_prefers_native_web_search", lambda: True)
    monkeypatch.setattr(codex_mod, "_openai_prefers_native_web_search", lambda: True)
    client_tool = [{"type": "function", "name": "web_search", "parameters": {}}]

    def wire(xai, codex):
        return codex_mod._alias_wire_tools(list(client_tool), {}, xai, codex)[0]

    _set_allowance_in_config(0)  # control: no allowance, the server-side built-in replaces the client tool
    assert wire(True, False) == wire(False, True) == [{"type": "web_search"}]

    _set_allowance_in_config(2)
    assert [t["name"] for t in wire(True, False)] == [codex_mod._XAI_CLIENT_WEB_SEARCH_ALIAS]
    assert wire(False, True) == client_tool

    # A backend that exists only as the server-side built-in is refused, never silently uncapped.
    native = _CountingProvider()
    native.name = "openai-native"
    wsa.begin_root_run()
    refused = _memoized_search(native, "alpha", 5)
    assert refused["allowance_unsupported"] and native.calls == []
