"""Durable webhook receipts: redelivery after a restart is a duplicate, and every outcome is on record."""

import asyncio
import hashlib
import hmac
import json
import threading
import weakref
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH
from gateway.platforms.webhooks import receipts as webhook_receipts
from gateway.platforms.webhooks.receipts import read_history, receipts_path
from hermes_constants import get_hermes_home
from tests.waiting import async_wait_until

ROUTES = {
    "alerts": {"secret": _INSECURE_NO_AUTH, "deliver": "telegram", "deliver_only": True,
               "deliver_extra": {"chat_id": "fake-chat"}, "prompt": "alert {n}", "events": ["push"]},
}


def _new_process(monkeypatch) -> None:
    """Adapters made from here on are a restarted gateway process: none of this process's holds on
    the receipts database (an adapter replaced in the same process shares them)."""
    monkeypatch.setattr(webhook_receipts, "_PROCESS_HOLDS", weakref.WeakValueDictionary())


def _gateway(sent: list, reject: bool = False, **extra) -> WebhookAdapter:
    """A fresh adapter process: same HERMES_HOME, empty memory, a recording Telegram target."""
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0, "routes": ROUTES,
                                                                 **extra}))
    target = AsyncMock()

    async def send(chat_id, content, **_kw):
        sent.append(content)
        return SendResult(success=not reject, error="chat not found" if reject else None)

    target.send = send
    runner = MagicMock()
    runner.adapters = {Platform.TELEGRAM: target}
    runner._authorization_adapter = lambda platform, profile=None: runner.adapters.get(platform)
    runner.config.get_home_channel.return_value = None
    adapter.gateway_runner = runner
    return adapter


async def _post(adapter, delivery_id, event="push", n=1, full=False):
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/webhooks/alerts", data=json.dumps({"n": n}),
                                     headers={"X-GitHub-Delivery": delivery_id, "X-GitHub-Event": event,
                                              "Content-Type": "application/json"})
        body = await response.json()
        return (response.status, body) if full else (response.status, body.get("status"))


@pytest.mark.asyncio
async def test_structured_event_metadata_does_not_break_delivery_or_leak_into_history():
    sent = []
    adapter = _gateway(sent, routes={"alerts": {**ROUTES["alerts"], "events": []}})
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        for n, value in enumerate(({"nested": "private"}, ["private"])):
            response = await client.post("/webhooks/alerts", json={"n": n, "type": value})
            assert response.status == 200 and (await response.json())["status"] == "delivered"
    assert sent == ["alert 0", "alert 1"]
    assert [row["event_type"] for row in read_history(receipts_path(get_hermes_home()))] == ["unknown", "unknown"]


@pytest.mark.asyncio
async def test_ignored_event_reason_does_not_record_structured_payload():
    adapter = _gateway([], routes={"alerts": {**ROUTES["alerts"], "events": ["push"]}})
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/webhooks/alerts", json={"type": {"nested": "private"}})
        assert (await response.json())["status"] == "ignored"
    row, = read_history(receipts_path(get_hermes_home()))
    assert row["event_type"] == "unknown"
    assert "private" not in row["reason"]


def _history(**kw):
    return [(r["outcome"], r["delivery_id"], r["reason"]) for r in
            read_history(receipts_path(get_hermes_home()), **kw)]


@pytest.mark.asyncio
async def test_redelivery_after_restart_is_a_duplicate_and_a_rejection_can_be_retried():
    sent = []
    assert await _post(_gateway(sent), "d-1") == (200, "delivered")
    restarted = _gateway(sent)  # gateway restart: the in-memory cache is gone
    assert await _post(restarted, "d-1") == (200, "duplicate")
    assert sent == ["alert 1"]

    # Two copies of one delivery racing each other: exactly one send. The loser is told to retry while
    # the winner is still sending, and is a duplicate only once that send settled.
    results = await asyncio.gather(_post(restarted, "d-2"), _post(restarted, "d-2"))
    winner, loser = sorted(results)
    assert winner == (200, "delivered") and loser in {(200, "duplicate"), (503, "in_progress")}
    assert sent == ["alert 1", "alert 1"]

    # A target that refused the message sent nothing, so the provider's retry goes through.
    assert await _post(_gateway(sent, reject=True), "d-3") == (502, "error")
    assert await _post(_gateway(sent), "d-3") == (200, "delivered")
    assert len(sent) == 4


@pytest.mark.asyncio
async def test_ignored_and_failed_deliveries_leave_receipts_with_the_reason():
    adapter = _gateway([])
    assert await _post(adapter, "skip-1", event="issues") == (200, "ignored")
    assert await _post(adapter, "ok-1") == (200, "delivered")
    assert await _post(adapter, "ok-1") == (200, "duplicate")
    history = _history()
    assert [h[:2] for h in history] == [("duplicate", "ok-1"), ("accepted", "ok-1"), ("ignored", "skip-1")]
    assert "issues" in history[2][2]
    assert _history(route="other") == []
    assert len(_history(limit=1)) == 1

    from hermes_cli.webhook import webhook_command
    from io import StringIO
    from contextlib import redirect_stdout
    out = StringIO()
    with redirect_stdout(out):
        webhook_command(SimpleNamespace(webhook_action="history", route="alerts", limit=5))
    text = out.getvalue()
    assert "ignored" in text and "skip-1" in text and "deliver:telegram" in text


@pytest.mark.asyncio
async def test_a_delivery_that_keeps_failing_gets_a_terminal_answer_and_is_queryable():
    sent = []
    for _ in range(2):  # the target refuses twice, across a restart
        assert await _post(_gateway(sent, reject=True, max_delivery_attempts=2), "d-9") == (502, "error")
    # Other traffic trims the history rows of those failures; the attempt count survives the trim.
    import sqlite3
    with sqlite3.connect(receipts_path(get_hermes_home())) as conn:
        conn.execute("DELETE FROM receipts WHERE delivery_id = 'd-9'")
    for _ in range(2):  # every later retry gets the same terminal answer
        status, body = await _post(_gateway(sent, max_delivery_attempts=2), "d-9", full=True)
        assert (status, body["status"], body["terminal"], body["attempts"]) == (200, "failed", True, 2)
    assert len(sent) == 2  # the healthy target was never tried a third time
    assert await _post(_gateway(sent, max_delivery_attempts=2), "d-10") == (200, "delivered")  # fresh id runs

    from contextlib import redirect_stdout
    from io import StringIO
    from hermes_cli.webhook import webhook_command
    out = StringIO()
    with redirect_stdout(out):
        webhook_command(SimpleNamespace(webhook_action="history", route=None, limit=20, delivery="d-9",
                                        outcome=None, json=True))
    rows = json.loads(out.getvalue())
    assert [r["outcome"] for r in rows] == ["failed"] * 2  # the two terminal answers; the trimmed rows are gone
    assert {r["delivery_id"] for r in rows} == {"d-9"}
    assert "gave up after 2 failed attempts" in rows[0]["reason"]


def test_each_failure_leaves_the_retry_window_on_its_own(tmp_path):
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    from gateway.platforms.webhooks.receipts import FAILED, WebhookReceipts
    store = WebhookReceipts(tmp_path / "r.db", retention_days=1 / 24)  # a one-hour window
    identity = _WebhookDeliveryIdentity.from_parts(None, "alerts", "d-1")
    for minute in (0, 40, 80):
        store.record(identity, "push", FAILED, "target rejected", "", 1_000_000 + minute * 60)
    # At minute 90 the failure from minute 0 is outside the window; the other two are inside.
    assert store.failed_attempts(identity, 1_000_000 + 90 * 60) == 2


def test_history_shows_each_profile_only_its_own_deliveries(monkeypatch):
    """One host gateway files every profile's deliveries at the root; a named profile's own gateway
    (bare routes, labelled ``default``) files them in its home. Each CLI sees exactly its own."""
    from contextlib import redirect_stdout
    from io import StringIO
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    from gateway.platforms.webhooks.receipts import ACCEPTED, WebhookReceipts
    from hermes_cli.webhook import webhook_command

    root = get_hermes_home()
    (root / "config.yaml").touch()
    named = root / "profiles" / "b"
    named.mkdir(parents=True)
    host, own = WebhookReceipts(receipts_path(root)), WebhookReceipts(receipts_path(named))
    for store, label, route, at in ((host, None, "ra", 1.0), (host, "b", "rb", 2.0), (own, None, "rb-own", 3.0)):
        store.record(_WebhookDeliveryIdentity.from_parts(label, route, "d-1"), "push", ACCEPTED, "", "", at)

    def history(home):
        monkeypatch.setenv("HERMES_HOME", str(home))
        out = StringIO()
        with redirect_stdout(out):
            webhook_command(SimpleNamespace(webhook_action="history", route=None, limit=20, json=True))
        return [(row["profile"], row["route"]) for row in json.loads(out.getvalue())]

    assert history(root) == [("default", "ra")]
    assert history(named) == [("b", "rb-own"), ("b", "rb")]
    assert history(root) == [("default", "ra")]


@pytest.mark.asyncio
@pytest.mark.parametrize("coalesced", [False, True], ids=["immediate", "coalesced"])
async def test_a_bare_route_profile_routes_sends_to_beta_is_beta_history_not_default(monkeypatch, coalesced):
    """``gateway.profile_routes`` re-homes a bare ``/webhooks/gh`` delivery to ``beta`` at admission:
    its receipt is beta's history, never default's. Its claim key stays the URL label (``default``),
    so a provider retry still dedupes; an explicit ``/p/beta/`` row is beta's as before."""
    from contextlib import redirect_stdout
    from io import StringIO
    from gateway.platforms import webhook_ingress
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    from gateway.platforms.webhooks.receipts import ACCEPTED, WebhookReceipts
    from hermes_cli.webhook import webhook_command

    root = get_hermes_home()
    (root / "config.yaml").touch()
    (root / "profiles" / "beta").mkdir(parents=True)
    route = {"secret": _INSECURE_NO_AUTH, "prompt": "PR {n}"}
    if coalesced:
        route["coalesce"] = {"key": "n", "window_seconds": 0.05}
    adapter = _gateway([], routes={"gh": route})
    runner: Any = adapter.gateway_runner
    runner.session_authorities, runner.session_runtime_descriptor = None, {}
    runner._profile_name_for_source.return_value = "beta"  # the profile_routes match
    admitted = []

    async def admit(_adapter, event):
        admitted.append(event.source.profile)
        return SimpleNamespace(admission_id=f"adm-{len(admitted)}", ref=SimpleNamespace(profile_id="beta"))

    monkeypatch.setattr(webhook_ingress, "admit_producer", admit)
    monkeypatch.setattr(adapter, "_finalize_delivery", AsyncMock(return_value=None))
    adapter._message_handler = SimpleNamespace(__self__=SimpleNamespace())  # ty: ignore[invalid-assignment]
    monkeypatch.setattr("gateway.session_authorities.authority_for_profile_id", lambda _runner, pid: object())
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/webhooks/gh", json={"n": 7}, headers={"X-GitHub-Delivery": "d-7"})
        assert response.status == 202
        if coalesced:
            await async_wait_until(lambda: not adapter._background_tasks and admitted, timeout=5)
            retry = await client.post("/webhooks/gh", json={"n": 7}, headers={"X-GitHub-Delivery": "d-7"})
            assert (await retry.json())["status"] == "duplicate"  # same claim key: the retry dedupes
    assert admitted == ["beta"]
    WebhookReceipts(receipts_path(root)).record(  # an explicit /p/beta/ delivery (control)
        _WebhookDeliveryIdentity.from_parts("beta", "gh", "d-8"), "push", ACCEPTED, "", "", 1.0)
    assert {row["profile"] for row in read_history(receipts_path(root), delivery_id="d-7")} == {"default"}

    def history(home):
        monkeypatch.setenv("HERMES_HOME", str(home))
        out = StringIO()
        with redirect_stdout(out):
            webhook_command(SimpleNamespace(webhook_action="history", route=None, limit=20, json=True))
        return sorted({(row["profile"], row["delivery_id"]) for row in json.loads(out.getvalue())})

    assert history(root) == []  # the coalesced retry's duplicate row is beta's too
    assert history(root / "profiles" / "beta") == [("beta", "d-7"), ("beta", "d-8")]



async def _post_cron(adapter, route, n=1, retry_after=None):
    """A GitHub-signed delivery to a ``cron_job`` route (its identity is the signed body)."""
    adapter._routes = {name: {"secret": "s", "prompt": "x", "cron_job": "count"} for name in ("nightly", "other")}
    body = json.dumps({"action": "opened", "n": n}).encode()
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    headers = {"X-Hub-Signature-256": "sha256=" + hmac.new(b"s", body, hashlib.sha256).hexdigest(),
               "X-GitHub-Delivery": "d-1", "X-GitHub-Event": "issues", "Content-Type": "application/json"}
    async with TestClient(TestServer(app)) as client:
        response = await client.post(f"/webhooks/{route}", data=body, headers=headers)
        if retry_after is not None:
            retry_after.append(response.headers.get("Retry-After"))
        return response.status, await response.json()


@pytest.mark.asyncio
async def test_signed_cron_replay_after_restart_returns_its_receipt_and_a_cut_short_run_is_quarantined(monkeypatch):
    fired, finish = [], threading.Event()
    finish.set()

    def run(job, _context):
        fired.append(job["id"])
        finish.wait(10)
        return {"success": True}

    with patch("tools.cronjob_tools.admit_job_for_event", return_value={"claimed": True, "job": {"id": "count"}}), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=run):
        gateway = _gateway([])
        first = await _post_cron(gateway, "nightly")
        await asyncio.gather(*gateway._background_tasks)
        replay = await _post_cron(_gateway([]), "nightly")  # a restarted gateway: nothing in memory
        other_route = await _post_cron(_gateway([]), "other")
        assert (first[0], other_route[0]) == (202, 202)
        assert replay[0] == 200 and replay[1]["status"] == "duplicate", replay
        assert replay[1]["receipt"]["run"] == "completed" and replay[1]["receipt"]["ref"] == "cron_job:count"

        # Ambiguous handoff: a gateway started the run and stopped before it finished.
        finish.clear()
        dying = _gateway([])
        assert (await _post_cron(dying, "nightly", n=2))[0] == 202
        await async_wait_until(lambda: len(fired) == 3, timeout=10)
        _new_process(monkeypatch)
        cut_short = await _post_cron(_gateway([]), "nightly", n=2)
        again = await _post_cron(_gateway([]), "nightly", n=2)
        finish.set()
        await asyncio.gather(*dying._background_tasks)
    assert fired == ["count", "count", "count"]
    assert cut_short[0] == 200 and cut_short[1]["status"] == "quarantined", cut_short
    assert again[1]["status"] == "quarantined" and again[1]["receipt"]["run"] == "quarantined"
    reasons = [reason for outcome, delivery, reason in _history(route="nightly")
               if outcome == "quarantined" and delivery == cut_short[1]["delivery_id"]]
    assert len(reasons) >= 2 and all("cron run" in reason for reason in reasons)

@pytest.mark.asyncio
async def test_a_cron_run_whose_start_cannot_be_recorded_never_fires_and_its_retry_does():
    """SQLite locked right after the claim: the run-started mark cannot land, so the delivery is refused
    retryably with the job never claimed or fired; once the lock clears, the retry fires exactly once."""
    import sqlite3
    fired = []
    admit = MagicMock(return_value={"claimed": True, "job": {"id": "count"}})
    with patch("tools.cronjob_tools.admit_job_for_event", admit), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}):
        gateway = _gateway([])
        store = gateway._receipts
        with store._connect() as conn:
            conn.execute("PRAGMA busy_timeout = 200")  # fail fast instead of the 5 s production wait
        locker = sqlite3.connect(receipts_path(get_hermes_home()), check_same_thread=False, isolation_level=None)
        claim = store.claim

        def claim_then_lock(*args):
            row_id = claim(*args)
            locker.execute("BEGIN IMMEDIATE")  # another writer holds the database from here on
            return row_id

        with patch.object(store, "claim", side_effect=claim_then_lock):
            refused = await _post_cron(gateway, "nightly")
        await asyncio.gather(*gateway._background_tasks)
        locker.rollback()
        assert refused[0] == 503 and fired == [] and not admit.called, refused

        retried = await _post_cron(gateway, "nightly")
        await asyncio.gather(*gateway._background_tasks)
        replay = await _post_cron(_gateway([]), "nightly")  # a restarted gateway
    locker.close()
    assert retried[0] == 202 and fired == ["count"]
    assert replay[1]["status"] == "duplicate" and replay[1]["receipt"]["run"] == "completed", replay


def test_abandoning_a_claim_counts_no_attempt_and_touches_only_its_unsettled_generation(tmp_path):
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    from gateway.platforms.webhooks.receipts import ACCEPTED, Exhausted, WebhookReceipts
    store = WebhookReceipts(tmp_path / "r.db")
    identity = _WebhookDeliveryIdentity.from_parts(None, "alerts", "d-1")
    first = store.claim(identity, "push", 1_000.0, max_attempts=1)
    assert store.handoff([first], "handed off")
    store.abandon(first, "cut short before the send")  # handed off, but the send was never invoked
    second = store.claim(identity, "push", 1_001.0, max_attempts=1)
    assert isinstance(second, int) and second != first and store.failed_attempts(identity, 1_001.0) == 0
    store.abandon(first, "late")  # a stale generation never reaches the newer claim
    store.settle(second, identity, ACCEPTED, "", "", keep_claim=True)
    store.abandon(second, "late")  # nor rewrites a settled one
    assert store.claim(identity, "push", 1_002.0, max_attempts=1) is None
    # A failed effect still spends the attempt.
    other = _WebhookDeliveryIdentity.from_parts(None, "alerts", "d-2")
    store.release(store.claim(other, "push", 1_000.0, max_attempts=1), other, "batch was not admitted")
    assert store.claim(other, "push", 1_001.0, max_attempts=1) == Exhausted(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("cut_at", ["start_run", "admit_job_for_event"])
async def test_a_cron_request_cut_short_never_strands_its_run_or_fires_twice(cut_at):
    """The request is cancelled the moment its run-start mark (or the job's admission) lands. Before
    admission nothing fired: the mark is cleared and the retry runs it once. After admission the job
    runs once anyway and the retry is answered from its receipt; a fresh delivery is never blocked."""
    fired, reached, release = [], threading.Event(), threading.Event()

    def block(result):
        reached.set()
        release.wait(10)
        return result

    def admit(_ref):
        result = {"claimed": True, "job": {"id": "count"}}
        return block(result) if cut_at == "admit_job_for_event" and not fired else result

    gateway = _gateway([])
    gateway._max_delivery_attempts = 1
    store = gateway._receipts
    start_run = store.start_run
    handlers, handle_webhook = [], gateway._handle_webhook

    async def handle(request):  # the request's own task, to cut it short like a dropped connection
        handlers.append(asyncio.current_task())
        return await handle_webhook(request)

    gateway._handle_webhook = handle
    with patch("tools.cronjob_tools.admit_job_for_event", side_effect=admit), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}), \
            patch.object(store, "start_run", side_effect=lambda *a: block(start_run(*a))
                         if cut_at == "start_run" and not reached.is_set() else start_run(*a)):
        cut = asyncio.ensure_future(_post_cron(gateway, "nightly"))
        await async_wait_until(reached.is_set, timeout=10)
        handlers[0].cancel()
        release.set()
        await asyncio.gather(cut, return_exceptions=True)
        await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
        assert fired == ([] if cut_at == "start_run" else ["count"])
        retried = await _post_cron(gateway, "nightly")
        await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
        fresh = await _post_cron(gateway, "nightly", n=2)
        await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
    if cut_at == "start_run":
        assert retried[0] == 202, retried
    else:
        assert retried[0] == 200 and retried[1]["receipt"]["run"] == "completed", retried
    assert fresh[0] == 202 and fired == ["count", "count"], fresh
    assert not store._running and not store._live


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["cron_refused", "cron_admitted", "direct"])
async def test_a_request_cut_short_while_filing_its_answer_still_files_it_once(path):
    """The request is cancelled as its answer starts filing. The adapter files it anyway, exactly once,
    and lets the claim go only after: a refused cron delivery's retry runs, an admitted one runs once
    and its retry is answered from the receipt, a direct send is a duplicate; none is quarantined."""
    from gateway.platforms.webhooks import receipts as webhook_receipts
    fired, sent, filings, gate = [], [], [], asyncio.Event()
    file_receipt = webhook_receipts.file_receipt

    async def gated_file_receipt(store, receipt, response):
        filings.append(response.status)
        if len(filings) == 1:
            await gate.wait()
        return await file_receipt(store, receipt, response)

    admit = MagicMock(return_value={"claimed": True, "job": {"id": "count"}})
    if path == "cron_refused":  # the job is missing, then created before the provider retries
        admit.side_effect = [{"claimed": False, "error": "Cron job 'count' not found."},
                             {"claimed": True, "job": {"id": "count"}}]
    gateway = _gateway(sent)
    handlers, handle_webhook = [], gateway._handle_webhook

    async def handle(request):  # the request's own task, to cut it short like a dropped connection
        handlers.append(asyncio.current_task())
        return await handle_webhook(request)

    gateway._handle_webhook = handle
    post = (lambda adapter: _post(adapter, "d-1")) if path == "direct" else (
        lambda adapter: _post_cron(adapter, "nightly"))
    with patch("tools.cronjob_tools.admit_job_for_event", admit), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}), \
            patch.object(webhook_receipts, "file_receipt", side_effect=gated_file_receipt):
        cut = asyncio.ensure_future(post(gateway))
        await async_wait_until(lambda: filings, timeout=10)
        handlers[0].cancel()
        await asyncio.gather(cut, return_exceptions=True)
        gate.set()
        await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
        filed, filings_before_retry = _history(), len(filings)
        restarted = _gateway(sent)  # a restarted gateway: nothing held in memory
        retried = await post(restarted)
        await async_wait_until(lambda: not restarted._background_tasks, timeout=10)  # its cron run too
    assert filings_before_retry == 1 and len(filed) == 1, (filings, filed)  # filed once, by the adapter
    assert not gateway._receipts._live and not gateway._receipts._running
    if path == "cron_refused":
        assert filed[0][0] == "failed" and retried[0] == 202 and fired == ["count"], (filed, retried)
    elif path == "cron_admitted":
        assert filed[0][:1] == ("accepted",) and fired == ["count"], filed
        assert retried[0] == 200 and retried[1]["status"] == "duplicate", retried
        assert retried[1]["receipt"]["run"] == "completed", retried
    else:
        assert filed[0][0] == "accepted" and retried == (200, "duplicate") and sent == ["alert 1"], retried


@pytest.mark.asyncio
@pytest.mark.parametrize("lands", [True, False])
async def test_adapter_teardown_while_a_cron_answer_files_still_runs_the_accepted_job_once(lands):
    """An admitted cron delivery's request is cut short as its answer starts filing, then the adapter
    tears down. Teardown is bounded even if that write is slow to land; the 202 it files is true: the
    job runs exactly once after it, and a repeat reads the run completed, never quarantined or fired again."""
    import time
    from gateway.platforms.webhooks import receipts as webhook_receipts
    fired, filings, gate = [], [], asyncio.Event()
    file_receipt = webhook_receipts.file_receipt

    async def gated_file_receipt(store, receipt, response):
        filings.append(response.status)
        if len(filings) == 1:
            await gate.wait()
        return await file_receipt(store, receipt, response)

    gateway = _gateway([])
    handlers, handle_webhook = [], gateway._handle_webhook

    async def handle(request):
        handlers.append(asyncio.current_task())
        return await handle_webhook(request)

    gateway._handle_webhook = handle
    with patch("tools.cronjob_tools.admit_job_for_event", return_value={"claimed": True, "job": {"id": "count"}}), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}), \
            patch.object(webhook_receipts, "file_receipt", side_effect=gated_file_receipt):
        cut = asyncio.ensure_future(_post_cron(gateway, "nightly"))
        await async_wait_until(lambda: filings, timeout=10)
        handlers[0].cancel()
        await asyncio.gather(cut, return_exceptions=True)
        if lands:
            asyncio.get_running_loop().call_later(0.2, gate.set)
        started = time.monotonic()
        await gateway.cancel_background_tasks()
        assert time.monotonic() - started < 8
        gate.set()
        store = gateway._receipts
        await async_wait_until(lambda: not gateway._cron_deliveries and not store._running, timeout=10)
        assert fired == ["count"] and not store._live, (fired, store._live)
        filed = _history()
        retried = await _post_cron(gateway, "nightly")  # the same process, after a reconnect
        await async_wait_until(lambda: not gateway._cron_deliveries, timeout=10)
    assert [row[0] for row in filed] == ["accepted"] and fired == ["count"], (filed, fired)
    assert retried[0] == 200 and retried[1]["status"] == "duplicate", retried
    assert retried[1]["receipt"]["run"] == "completed", retried


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["cron", "direct"])
@pytest.mark.parametrize("request_cut", [False, True])
async def test_teardown_before_the_answer_filing_first_runs_still_files_it_once(path, request_cut):
    """Adapter teardown cancels every task the request starts once its answer is built, before any of
    them first runs (and the request may be cut at the same instant). The answer is still filed once,
    the claim let go, an admitted cron job runs once and the drain count returns: nothing waits forever."""
    import time
    from gateway import cron_fire
    fired, sent, handlers, armed = [], [], [], []
    held = cron_fire.admissions_in_flight()  # fires other tests' gateways may still hold

    class TornDown(set):
        def add(self, task):  # teardown's cancel, landing before the task's first tick
            super().add(task)
            if armed:
                task.cancel()
                if request_cut:
                    handlers[0].cancel()

    gateway = _gateway(sent)
    gateway._background_tasks = TornDown()
    handle_webhook, process = gateway._handle_webhook, gateway._process_webhook

    async def handle(request):
        handlers.append(asyncio.current_task())
        return await handle_webhook(request)

    async def answer_built(request):
        response = await process(request)
        armed.append(True)
        return response

    gateway._handle_webhook, gateway._process_webhook = handle, answer_built
    post = (lambda: _post(gateway, "d-1")) if path == "direct" else (lambda: _post_cron(gateway, "nightly"))
    store = gateway._receipts
    with patch("tools.cronjob_tools.admit_job_for_event", return_value={"claimed": True, "job": {"id": "count"}}), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}):
        first = (await asyncio.gather(post(), return_exceptions=True))[0]
        started = time.monotonic()
        await gateway.cancel_background_tasks()
        assert time.monotonic() - started < 8
        await async_wait_until(lambda: not gateway._cron_deliveries and not store._live and not store._running
                               and cron_fire.admissions_in_flight() == held, timeout=5)
        filed = _history()
        armed.clear()
        retried = await post()
        await async_wait_until(lambda: not gateway._background_tasks and not gateway._cron_deliveries, timeout=10)
    assert [row[0] for row in filed] == ["accepted"], filed
    if path == "cron":
        assert fired == ["count"] and retried[0] == 200 and retried[1]["receipt"]["run"] == "completed", retried
        assert request_cut or first[0] == 202, first
    else:
        assert sent == ["alert 1"] and retried == (200, "duplicate"), (sent, retried)
        assert request_cut or first == (200, "delivered"), first


@pytest.mark.asyncio
async def test_adapter_teardown_mid_cron_run_still_records_the_run_once_it_finishes():
    """The adapter tears down while an admitted cron job runs on its worker thread. The job finishes
    there anyway, so its receipt records it completed (fired once), never "running" forever."""
    fired, release = [], threading.Event()

    def run(job, _context):
        fired.append(job["id"])
        release.wait(10)
        return {"success": True}

    gateway = _gateway([])
    with patch("tools.cronjob_tools.admit_job_for_event", return_value={"claimed": True, "job": {"id": "count"}}), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=run):
        assert (await _post_cron(gateway, "nightly"))[0] == 202
        await async_wait_until(lambda: fired, timeout=10)
        await gateway.cancel_background_tasks()
        release.set()
        await async_wait_until(lambda: not gateway._receipts._running, timeout=10)
        again = await _post_cron(gateway, "nightly")
        await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
    assert fired == ["count"] and again[0] == 200 and again[1]["receipt"]["run"] == "completed", again


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed", [True, False])
async def test_adapter_teardown_during_cron_admission_answers_what_admission_did(claimed):
    """The adapter tears down while a cron delivery's admission is still claiming the job. Teardown
    stays bounded and the gateway drain counts the delivery throughout. The answer is what admission
    did: a claimed job is 202 and runs exactly once (a repeat reads it completed, never quarantined);
    an unclaimed one is 503, its claim given back and nothing fired."""
    import time
    from gateway import cron_fire
    entered, release, fired = threading.Event(), threading.Event(), []
    held = cron_fire.admissions_in_flight()  # fires other tests' gateways may still hold

    def admit(_ref):
        entered.set()
        release.wait(10)
        return {"claimed": True, "job": {"id": "count"}} if claimed else {"claimed": False, "error": "busy"}

    gateway = _gateway([])
    with patch("tools.cronjob_tools.admit_job_for_event", side_effect=admit), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}):
        posted = asyncio.ensure_future(_post_cron(gateway, "nightly"))
        await async_wait_until(entered.is_set, timeout=10)
        assert cron_fire.admissions_in_flight() == held + 1  # pre-run: the drain already waits on it
        asyncio.get_running_loop().call_later(0.3, release.set)
        started = time.monotonic()
        await gateway.cancel_background_tasks()
        assert time.monotonic() - started < 8
        await asyncio.gather(posted, return_exceptions=True)  # teardown may also cut the request itself
        await async_wait_until(lambda: not gateway._cron_deliveries and not gateway._receipts._live, timeout=10)
        filed = _history()
        assert cron_fire.admissions_in_flight() == held and not gateway._receipts._running
        retried = await _post_cron(gateway, "nightly")  # the same process, after a reconnect
        await async_wait_until(lambda: not gateway._cron_deliveries, timeout=10)
    assert len(filed) == 1, filed
    if claimed:  # the job was claimed: its answer is the 202, and the job runs exactly once
        assert filed[0][0] == "accepted" and fired == ["count"], (filed, fired)
        assert retried[0] == 200 and retried[1]["receipt"]["run"] == "completed", retried
    else:
        assert filed[0][0] == "failed" and retried[0] == 503 and fired == [], (filed, retried, fired)


@pytest.mark.asyncio
async def test_adapter_teardown_while_an_accepted_cron_run_waits_for_a_thread_still_runs_it_once():
    """An accepted cron job's run is queued behind a busy worker thread when the adapter tears down.
    Teardown stays bounded and does not drop the queued run: it fires once a thread frees up and its
    receipt records it completed, never "running" forever with the job lost."""
    import concurrent.futures
    import functools
    import time
    from gateway import cron_fire
    busy, fired = threading.Event(), []
    held = cron_fire.admissions_in_flight()  # fires other tests' gateways may still hold
    queued = threading.Event()

    class OneBusyThread(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            call = fn.args if isinstance(fn, functools.partial) else args
            if any(getattr(a, "__func__", None) is WebhookAdapter._run_and_record_cron_job for a in call):
                super().submit(busy.wait, 10)  # the run queues behind it
                queued.set()
            return super().submit(fn, *args, **kwargs)

    loop = asyncio.get_running_loop()
    executor = OneBusyThread(max_workers=1)
    loop.set_default_executor(executor)
    gateway = _gateway([])
    try:
        with patch("tools.cronjob_tools.admit_job_for_event", return_value={"claimed": True, "job": {"id": "count"}}), \
                patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                      {"success": True}):
            assert (await _post_cron(gateway, "nightly"))[0] == 202
            await async_wait_until(queued.is_set, timeout=10)
            started = time.monotonic()
            await gateway.cancel_background_tasks()
            assert time.monotonic() - started < 8
            assert cron_fire.admissions_in_flight() == held + 1  # queued for a thread: the drain still waits on it
            busy.set()
            await async_wait_until(lambda: fired and not gateway._receipts._running, timeout=10)
            await async_wait_until(lambda: cron_fire.admissions_in_flight() == held, timeout=10)
            again = await _post_cron(gateway, "nightly")
            await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
    finally:
        busy.set()
        executor.shutdown(wait=True)
    assert fired == ["count"] and again[0] == 200 and again[1]["receipt"]["run"] == "completed", (fired, again)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["locked", "locked_requester_gone", "refused"])
async def test_a_cron_start_the_store_cannot_record_spends_no_attempt_but_a_refused_admission_does(case):
    """Cap of one. Another SQLite writer takes the database as the run-start mark is written and holds
    it until the delivery is done, so neither the mark nor the 503's receipt can land (the request may
    be gone by then too): nothing was attempted, so the retry fires the job exactly once. A genuinely
    refused admission is a failed attempt and its retry gets the terminal answer."""
    import sqlite3
    fired, reached, release = [], threading.Event(), threading.Event()
    admitted = {"claimed": True, "job": {"id": "count"}}
    admit = MagicMock(return_value={"claimed": False, "error": "busy"} if case == "refused" else admitted)
    gateway = _gateway([])
    gateway._max_delivery_attempts = 1
    store = gateway._receipts
    with store._connect() as conn:
        conn.execute("PRAGMA busy_timeout = 200")  # fail fast instead of the 5 s production wait
    locker = sqlite3.connect(receipts_path(get_hermes_home()), check_same_thread=False, isolation_level=None)
    start_run, handlers, handle_webhook = store.start_run, [], gateway._handle_webhook

    def start_run_under_lock(*args):
        if case == "locked_requester_gone":
            reached.set()
            release.wait(10)  # the request is cut short meanwhile
        locker.execute("BEGIN IMMEDIATE")  # a real second writer holds the database from here on
        return start_run(*args)

    async def handle(request):
        handlers.append(asyncio.current_task())
        return await handle_webhook(request)

    gateway._handle_webhook = handle
    with patch("tools.cronjob_tools.admit_job_for_event", admit), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}):
        with patch.object(store, "start_run", side_effect=start_run if case == "refused" else start_run_under_lock):
            first = asyncio.ensure_future(_post_cron(gateway, "nightly"))
            if case == "locked_requester_gone":
                await async_wait_until(reached.is_set, timeout=10)
                handlers[0].cancel()
                release.set()
            first = (await asyncio.gather(first, return_exceptions=True))[0]
            await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
        if locker.in_transaction:
            locker.rollback()
        retried = await _post_cron(gateway, "nightly")
        await async_wait_until(lambda: not gateway._background_tasks, timeout=10)
    locker.close()
    if case == "refused":
        assert first[0] == 503 and retried[1].get("terminal") is True, (first, retried)
        assert fired == [] and admit.call_count == 1
        return
    assert case == "locked_requester_gone" or first[0] == 503, first
    assert retried[0] == 202 and fired == ["count"] and admit.call_count == 1, retried
    assert not store._running and not store._live and not store._unreleased


@pytest.mark.asyncio
@pytest.mark.parametrize("fence_up", ["at_entry", "while_marking_the_run"])
async def test_a_cron_delivery_refused_by_the_drain_fence_claims_nothing_and_its_retry_runs_once(fence_up):
    """A stop begins before a cron delivery's job is claimed: at the request, or while its run-start mark
    is being written. It is refused retryably (503 + Retry-After) with nothing claimed, fired or held by
    the drain, and its receipt claim is given back uncounted: with one attempt allowed, the retry after
    the restart still runs the job exactly once."""
    from gateway import cron_fire
    fired, held = [], cron_fire.admissions_in_flight()
    admit = MagicMock(return_value={"claimed": True, "job": {"id": "count"}})
    with patch("tools.cronjob_tools.admit_job_for_event", admit), \
            patch("tools.cronjob_tools._run_claimed_job", side_effect=lambda job, _c: fired.append(job["id"]) or
                  {"success": True}):
        gateway = _gateway([], max_delivery_attempts=1)
        runner, store = gateway.gateway_runner, gateway._receipts
        runner._draining = fence_up == "at_entry"
        start_run = store.start_run

        def stop_begins_mid_mark(*args):
            runner._draining = True
            return start_run(*args)

        with patch.object(store, "start_run", side_effect=stop_begins_mid_mark):
            retry_after = []
            status, _ = await _post_cron(gateway, "nightly", retry_after=retry_after)
            await async_wait_until(lambda: not gateway._cron_deliveries and not store._live, timeout=10)
        assert status == 503 and retry_after == ["60"] and not admit.called and fired == [], (status, fired)
        assert cron_fire.admissions_in_flight() == held and not store._running
        runner._draining = False  # the restarted gateway takes the producer's retry
        retried = await _post_cron(gateway, "nightly")
        await async_wait_until(lambda: not gateway._cron_deliveries and fired, timeout=10)
    assert retried[0] == 202 and fired == ["count"], (retried, fired)
