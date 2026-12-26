"""CDPSupervisor reconnect budget: a supervisor that attached once must not retry a dead
endpoint forever (#114172). No real Chrome — ``websockets.connect`` is stubbed."""

from __future__ import annotations

import asyncio

import pytest
import websockets

from browser import supervisor as bs


class _ClosingWebSocket:
    async def close(self):
        pass


@pytest.fixture
def unregister():
    task_ids: list[str] = []
    yield task_ids
    for task_id in task_ids:
        bs.SUPERVISOR_REGISTRY._pop(task_id)


def test_post_attach_reconnects_stop_at_budget_and_unregister(monkeypatch, unregister, caplog):
    """After the first attach, a dead endpoint gets MAX_POST_ATTACH_RECONNECT_FAILURES dials,
    one final warning, and the supervisor leaves the registry — never an unbounded loop."""
    supervisor = bs.CDPSupervisor(task_id="bounded-reconnect", cdp_url="ws://127.0.0.1:9222")
    bs.SUPERVISOR_REGISTRY._by_task[supervisor.task_id] = supervisor
    unregister.append(supervisor.task_id)
    budget = bs.MAX_POST_ATTACH_RECONNECT_FAILURES
    dials = 0

    async def connect(*_args, **_kwargs):
        nonlocal dials
        dials += 1
        if dials == 1:
            return _ClosingWebSocket()
        if dials <= budget + 1:
            raise ConnectionError("CDP endpoint is gone")
        await asyncio.Event().wait()  # would hang forever: the loop must never get here

    async def _noop(*_a, **_k):
        pass

    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)  # yield so wait_for's deadline can fire on an unbounded loop

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(supervisor, "_attach_initial_page", _noop)
    monkeypatch.setattr(supervisor, "_read_loop", _noop)
    monkeypatch.setattr(bs.asyncio, "sleep", fast_sleep)

    with caplog.at_level("WARNING", logger="browser.supervisor"):
        asyncio.run(asyncio.wait_for(supervisor._run(), timeout=2.0))

    assert dials == budget + 1  # attach + budgeted reconnects
    final = [r.getMessage() for r in caplog.records if "stopped after" in r.getMessage()]
    assert len(final) == 1 and f"{budget} failed reconnect" in final[0]
    assert supervisor.snapshot().active is False
    assert bs.SUPERVISOR_REGISTRY.get(supervisor.task_id) is None


def test_initial_connect_failure_stays_fatal_for_start(monkeypatch):
    """The budget is post-attach only: a first-dial failure still propagates to ``start()``."""
    supervisor = bs.CDPSupervisor(task_id="initial-failure", cdp_url="ws://127.0.0.1:9222")

    async def connect(*_args, **_kwargs):
        raise ConnectionError("CDP endpoint is unavailable")

    monkeypatch.setattr(websockets, "connect", connect)

    asyncio.run(supervisor._run())

    assert isinstance(supervisor._start_error, ConnectionError)
    assert supervisor._ready_event.is_set()
    assert supervisor.snapshot().active is False


def _fake_cdp(supervisor, monkeypatch, *, silent_sessions=()):
    """Stub ``_cdp`` with one existing page; sessions in ``silent_sessions`` never answer."""
    calls: list[tuple[str, dict, str | None]] = []
    attached = {"existing-tab": "existing-session", "fresh-tab": "fresh-session"}

    async def cdp(method, params=None, *, session_id=None, timeout=10.0):
        calls.append((method, params or {}, session_id))
        if session_id in silent_sessions:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=timeout)
        replies = {
            "Target.getTargets": {"targetInfos": [{"type": "page", "targetId": "existing-tab"}]},
            "Target.createTarget": {"targetId": "fresh-tab"},
            "Target.attachToTarget": {"sessionId": attached.get(params and params.get("targetId"), "")},
        }
        return {"result": replies.get(method, {})}

    async def _noop(*_a, **_k):
        pass

    monkeypatch.setattr(supervisor, "_cdp", cdp)
    monkeypatch.setattr(supervisor, "_install_dialog_bridge", _noop)
    return calls


def test_initial_attach_reuses_a_responsive_existing_page(monkeypatch):
    """Regression for #69331: an answering first tab is reused; no new tab accumulates."""
    supervisor = bs.CDPSupervisor(task_id="attach-reuse", cdp_url="ws://127.0.0.1:9222")
    calls = _fake_cdp(supervisor, monkeypatch)

    asyncio.run(supervisor._attach_initial_page())

    assert supervisor._page_session_id == "existing-session"
    assert "Target.createTarget" not in [m for m, _p, _s in calls]


def test_initial_attach_falls_back_to_fresh_page_when_first_tab_is_silent(monkeypatch):
    """Regression for #69331: a first tab that never answers ``Page.enable`` is detached and a
    fresh about:blank tab is attached instead of failing the supervisor start."""
    supervisor = bs.CDPSupervisor(task_id="attach-fallback", cdp_url="ws://127.0.0.1:9222")
    calls = _fake_cdp(supervisor, monkeypatch, silent_sessions={"existing-session"})
    monkeypatch.setattr(bs, "_INITIAL_PAGE_ENABLE_TIMEOUT_S", 0.05)

    asyncio.run(asyncio.wait_for(supervisor._attach_initial_page(), timeout=5.0))

    assert ("Target.detachFromTarget", {"sessionId": "existing-session"}, None) in calls
    assert ("Target.createTarget", {"url": "about:blank"}, None) in calls
    assert ("Target.attachToTarget", {"targetId": "fresh-tab", "flatten": True}, None) in calls
    assert supervisor._page_session_id == "fresh-session"


def test_start_error_names_exception_type_when_its_text_is_empty(monkeypatch):
    """A bare ``TimeoutError`` used to surface as ``CDP supervisor failed to start: `` (empty)."""
    supervisor = bs.CDPSupervisor(task_id="empty-start-error", cdp_url="ws://127.0.0.1:9222")

    async def run():
        raise TimeoutError()

    monkeypatch.setattr(supervisor, "_run", run)

    with pytest.raises(RuntimeError, match="TimeoutError"):
        supervisor.start(timeout=5.0)
