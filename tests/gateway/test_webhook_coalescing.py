"""Per-route webhook event coalescing (#92066): rapid distinct events on one entity debounce into
a single agent run on the latest event's state; unrelated or unkeyed events are never merged."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms import webhook, webhook_coalesce, webhook_ingress, webhook_replay
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH
from hermes_constants import get_hermes_home
from persistence import AuthorityRefusal
from tests.waiting import async_wait_until


def _make_adapter(routes=None):
    extra = {"host": "127.0.0.1", "port": 0, "routes": routes or {}, "rate_limit": 100}
    return WebhookAdapter(PlatformConfig(enabled=True, extra=extra))


def _capture_admissions(adapter, monkeypatch):
    """Stand in for the durable producer: the adapter admits every dispatched event through
    ``admit_producer`` (immediate and coalesced paths alike), never a spawned ``handle_message``.
    Returns the list of admitted events; the finalize task is a no-op."""
    admitted = []

    async def _admit(_adapter, event):
        admitted.append(event)
        return SimpleNamespace(admission_id=f"adm-{len(admitted)}", ref=SimpleNamespace(profile_id="default"))

    async def _finalize(event, authority, receipt):
        return None

    monkeypatch.setattr(webhook_ingress, "admit_producer", _admit)
    monkeypatch.setattr(adapter, "_finalize_delivery", _finalize)
    adapter._message_handler = SimpleNamespace(__self__=SimpleNamespace())
    monkeypatch.setattr("gateway.session_authorities.authority_for_profile_id", lambda runner, pid: object())
    return admitted


def _coalesce_route(**coalesce):
    return {"secret": _INSECURE_NO_AUTH, "prompt": "PR {pull_request.number}: {action}",
            "coalesce": coalesce or {"key": "pull_request.number"}}


def _mock_request(body: bytes, route_name: str = "pr", delivery_id: str = ""):
    req = MagicMock()
    req.headers = {"X-GitHub-Delivery": delivery_id} if delivery_id else {}
    req.content_length = len(body)
    req.match_info = {"route_name": route_name}
    req.method = "POST"

    async def _read():
        return body

    req.read = _read
    return req


def _payload(pr_number=None, action: str = "synchronize") -> bytes:
    body: dict = {"action": action}
    if pr_number is not None:
        body["pull_request"] = {"number": pr_number}
    return json.dumps(body).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("route, match", [
    ({**_coalesce_route(), "coalesce": {"window_seconds": 5}}, "coalesce block"),
    ({**_coalesce_route(), "coalesce": "pull_request.number"}, "coalesce block"),
    (_coalesce_route(key="pull_request.number", window_seconds=0), "window_seconds"),
    (_coalesce_route(key="pull_request.number", max_wait_seconds=True), "max_wait_seconds"),
    ({**_coalesce_route(), "deliver_only": True, "deliver": "telegram"}, "deliver_only"),
    ({**_coalesce_route(), "cron_job": "sweeper"}, "cron_job"),
])
async def test_invalid_coalesce_config_rejected_at_connect(route, match, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=match):
        await _make_adapter(routes={"pr": route}).connect()
    # The same block on a hot-reloaded dynamic route is skipped (warned), never admitted — it would
    # otherwise raise inside the request handler.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "webhook_subscriptions.json").write_text(json.dumps({"dyn": route}), encoding="utf-8")
    adapter = _make_adapter()
    adapter._reload_dynamic_routes()
    assert "dyn" not in adapter._routes


@pytest.mark.asyncio
async def test_rapid_same_entity_events_dispatch_once_with_latest(monkeypatch):
    """Three events on PR 7 → one run carrying the last event's prompt/delivery id and a superseded
    note; a different PR in the same burst is its own group; a provider retry (same delivery id)
    is dropped by idempotency before coalescing and is not counted."""
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=0.05)})
    admitted = _capture_admissions(adapter, monkeypatch)

    statuses = []
    for i, action in enumerate(["opened", "synchronize", "synchronize"]):
        resp = await adapter._handle_webhook(_mock_request(_payload(7, action), delivery_id=f"d{i}"))
        statuses.append((resp.status, json.loads(resp.text)["status"]))
    retry = await adapter._handle_webhook(_mock_request(_payload(7), delivery_id="d2"))
    other = await adapter._handle_webhook(_mock_request(_payload(8), delivery_id="other"))
    assert statuses == [(202, "coalesced")] * 3
    assert json.loads(retry.text)["status"] == "duplicate"
    assert json.loads(other.text)["status"] == "coalesced"
    assert admitted == []

    await asyncio.sleep(0.15)

    events = {e.message_id: e for e in admitted}
    assert set(events) == {"d2", "other"}
    assert "PR 7: synchronize" in events["d2"].text and "3 webhook events" in events["d2"].text
    assert "coalesced" not in events["other"].text
    assert adapter._coalescer.pending == {}


@pytest.mark.asyncio
async def test_max_wait_caps_starvation_and_unresolved_key_dispatches_immediately(monkeypatch):
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=10,
                                                          max_wait_seconds=0.1)})
    admitted = _capture_admissions(adapter, monkeypatch)

    # An event without the key field must not be folded into a shared "{pull_request.number}" group.
    resp = await adapter._handle_webhook(_mock_request(_payload(None, "created"), delivery_id="nokey"))
    assert json.loads(resp.text)["status"] == "accepted"
    assert len(admitted) == 1

    # A stream faster than the 10s window still dispatches once max_wait (0.1s) elapses.
    for i in range(3):
        await adapter._handle_webhook(_mock_request(_payload(5), delivery_id=f"s{i}"))
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.15)
    assert len(admitted) == 2
    assert "3 webhook events" in admitted[-1].text


@pytest.mark.asyncio
async def test_disconnect_flushes_pending_groups(monkeypatch):
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=60)})
    admitted = _capture_admissions(adapter, monkeypatch)
    await adapter._handle_webhook(_mock_request(_payload(4), delivery_id="pend"))
    assert admitted == []

    await adapter.disconnect()

    assert len(admitted) == 1
    assert admitted[0].message_id == "pend"
    assert adapter._coalescer.pending == {}


async def _gateway_life(monkeypatch, deliveries, *, stopping=False, refusals=(), runs=0):
    """One gateway process on the shared home: connect, take *deliveries*, then end with the event loop.
    Admission answers *refusals* first. A *stopping* gateway disconnects, once its session authority admits
    nothing more."""
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=30,
                                                          max_wait_seconds=30)})
    adapter.gateway_runner = SimpleNamespace(_draining=False, config=None, _profile_name_for_source=lambda *_a, **_k: None)
    admitted = _capture_admissions(adapter, monkeypatch)
    admit, waiting_refusals = webhook_ingress.admit_producer, list(refusals)

    async def admit_after_refusals(adapter_, event):
        if waiting_refusals:
            raise AuthorityRefusal(waiting_refusals.pop())
        return await admit(adapter_, event)

    monkeypatch.setattr(webhook_ingress, "admit_producer", admit_after_refusals)
    assert await adapter.connect()
    answers = [json.loads((await adapter._handle_webhook(
        _mock_request(_payload(7, action), delivery_id=delivery_id))).text).get("status")
        for delivery_id, action in deliveries]
    await async_wait_until(lambda: len(admitted) >= runs and not waiting_refusals and not adapter._background_tasks,
                           what="the owed groups admitted")
    if stopping:
        async def refuse(_adapter, _event):
            raise AuthorityRefusal("not_found")

        monkeypatch.setattr(webhook_ingress, "admit_producer", refuse)
        adapter.gateway_runner._draining = True
        await adapter.disconnect()
    return answers, admitted


@pytest.mark.parametrize("stopping, down_for, retry", [(False, 25 * 3600, "coalesced"), (True, 31, "duplicate")],
                         ids=["killed, down for a day", "stopped"])
def test_acknowledged_events_run_once_on_the_next_start(monkeypatch, stopping, down_for, retry):
    """The sender of a 202 never resends, so a gateway that ends inside the window still owes the run."""
    answers, admitted = asyncio.run(_gateway_life(monkeypatch, [("d0", "opened"), ("d1", "synchronize")], stopping=stopping))
    assert (answers, admitted) == (["coalesced", "coalesced"], [])

    clock = time.time
    monkeypatch.setattr(time, "time", lambda: clock() + 31)
    assert asyncio.run(_gateway_life(monkeypatch, [], refusals=["storage_unavailable"])) == ([], [])  # killed once refused
    monkeypatch.setattr(time, "time", lambda: clock() + 31 + down_for)
    monkeypatch.setattr(webhook_coalesce, "RETRY_SECONDS", 0)
    # An overdue group is due inside connect(), before the runner has registered the listener.
    answers, admitted = asyncio.run(_gateway_life(monkeypatch, [("d1", "synchronize")], refusals=["profile_mismatch"], runs=1))
    assert answers == [retry]
    assert [(e.message_id, "2 webhook events" in e.text) for e in admitted] == [("d1", True)]

    assert asyncio.run(_gateway_life(monkeypatch, [])) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("disk_full", [False, True])
async def test_a_refused_event_never_runs_after_the_newer_one(monkeypatch, disk_full):
    """d1 arrives while d0 is being admitted, and that admission is then refused; the disk may be full just then."""
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=0.01)})
    admitted = _capture_admissions(adapter, monkeypatch)
    admit, started, finish = webhook_ingress.admit_producer, asyncio.Event(), asyncio.Event()

    async def refuse_the_first(adapter_, event):
        if not finish.is_set():
            started.set()
            await finish.wait()
            raise AuthorityRefusal("storage_unavailable")
        return await admit(adapter_, event)

    monkeypatch.setattr(webhook_ingress, "admit_producer", refuse_the_first)
    await adapter._handle_webhook(_mock_request(_payload(7, "opened"), delivery_id="d0"))
    await started.wait()
    await adapter._handle_webhook(_mock_request(_payload(7, "synchronize"), delivery_id="d1"))
    save_group = webhook_coalesce.save_group

    def save_merged(home, group):
        if disk_full and group.superseded:
            raise OSError("No space left on device")
        save_group(home, group)

    monkeypatch.setattr(webhook_coalesce, "save_group", save_merged)
    closing = asyncio.create_task(adapter.disconnect())
    for _ in range(20):
        await asyncio.sleep(0)
    finish.set()
    await closing
    assert [(e.message_id, "2 webhook events" in e.text) for e in admitted] == [("d1", True)]
    assert webhook_coalesce.load_groups(get_hermes_home()) == []


def test_an_event_saved_as_the_listener_closes_is_not_lost(monkeypatch):
    """Shutdown cancels the request while its event is being written into the waiting group."""
    writing, finish = threading.Event(), threading.Event()
    save_group = webhook.save_group

    async def life():
        adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=30)})
        admitted = _capture_admissions(adapter, monkeypatch)
        assert await adapter.connect()
        await adapter._handle_webhook(_mock_request(_payload(7, "opened"), delivery_id="d0"))

        def slow_save(home, group):
            writing.set()
            finish.wait(5)
            save_group(home, group)

        monkeypatch.setattr(webhook, "save_group", slow_save)
        request = asyncio.create_task(
            adapter._handle_webhook(_mock_request(_payload(7, "synchronize"), delivery_id="d1")))
        await asyncio.to_thread(writing.wait, 5)
        request.cancel()
        closing = asyncio.create_task(adapter.disconnect())
        for _ in range(20):
            await asyncio.sleep(0)
        finish.set()
        await closing
        return admitted

    assert [(e.message_id, "2 webhook events" in e.text) for e in asyncio.run(life())] == [("d1", True)]


@pytest.mark.asyncio
async def test_disconnect_waits_for_an_admission_in_progress(monkeypatch):
    """Otherwise a reconnect loads the group, joins a new event to its file, and the old admission deletes it."""
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=0.01)})
    admitted = _capture_admissions(adapter, monkeypatch)
    admit, started, finish = webhook_ingress.admit_producer, asyncio.Event(), asyncio.Event()

    async def slow_admission(adapter_, event):
        started.set()
        await finish.wait()
        return await admit(adapter_, event)

    monkeypatch.setattr(webhook_ingress, "admit_producer", slow_admission)
    await adapter._handle_webhook(_mock_request(_payload(7), delivery_id="d0"))
    await started.wait()
    closing = asyncio.create_task(adapter.disconnect())
    for _ in range(20):
        await asyncio.sleep(0)
    assert not closing.done()
    finish.set()
    await closing
    assert [e.message_id for e in admitted] == ["d0"]


@pytest.mark.parametrize("module, write", [(webhook, "save_group"), (webhook_replay, "atomic_json_write")],
                         ids=["group", "receipt"])
def test_an_event_that_could_not_be_saved_is_retried_and_runs_once(monkeypatch, module, write):
    def disk_full(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as broken:
        broken.setattr(module, write, disk_full)
        assert asyncio.run(_gateway_life(monkeypatch, [("d0", "opened")])) == ([None], [])
    assert webhook_coalesce.load_groups(get_hermes_home()) == []  # nothing the sender's retry would not know of

    answers, _ = asyncio.run(_gateway_life(monkeypatch, [("d0", "opened")]))
    assert answers == ["coalesced"]
    clock = time.time
    monkeypatch.setattr(time, "time", lambda: clock() + 31)
    _, admitted = asyncio.run(_gateway_life(monkeypatch, [], runs=1))
    assert [(e.message_id, "webhook events" in e.text) for e in admitted] == [("d0", False)]
