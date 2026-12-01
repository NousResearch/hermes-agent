"""A live-owner run reports its admission's real state, not a hardcoded "running".

A run whose target is the canonical Bot Chat hands the turn to that chat's owner and follows the
owner's receipt (``_execute_run_via_live_owner``). It used to mark the run ``running`` the moment
the message entered the FIFO, so ``GET /v1/runs/{id}`` answered ``running`` for a turn sitting
behind every other admission in the queue.

The non-Bot-Chat lane answers the SAME endpoint through ``run_projection``
(``api_server_authority_runs.py``), which maps a queued admission to ``queued``. Two lanes, one
API, two contracts: that divergence is what these tests pin down.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import api_server_bot_chat as bot_chat
from gateway.platforms import api_server_runs as runs


class _FakeAdapter:
    """The run-status surface ``_execute_run_via_live_owner`` touches, and nothing else."""

    def __init__(self) -> None:
        self._run_statuses: dict = {}
        self._run_idempotency_ids: set = set()
        self._stopping_run_ids: set = set()
        self._shutdown_interrupted_run_ids: set = set()
        self._active_run_agents: dict = {}
        self._active_run_tasks: dict = {}
        self._run_approval_sessions: dict = {}
        self.gateway_runner = SimpleNamespace(session_authority=None)
        self.published: list[str] = []
        self.fail_next_publish = False

    def _set_run_status(self, run_id: str, status: str, **fields) -> dict:
        if self.fail_next_publish:
            self.fail_next_publish = False
            raise RuntimeError("status store is wedged")
        self.published.append(status)
        return runs._set_run_status(self, run_id, status, **fields)

    def _release_run_owner_if_forgotten(self, run_id: str) -> None:
        return None


def _launch(run_id: str = "run_live") -> SimpleNamespace:
    return SimpleNamespace(run_id=run_id, put_event=lambda event: None)


def _settles_at(final_status: str, *progress: str):
    """An ``await_live_delivery`` double that reports *progress* then settles at *final_status*."""

    async def _await(adapter, home, record, timeout, *, should_stop=None, on_record=None):
        for status in progress:
            if on_record is not None:
                on_record({**record, "status": status})
        return {**record, "status": final_status, "reply": "answered"}

    return _await


class TestLiveOwnerRunStatus:
    @pytest.mark.asyncio
    async def test_a_queued_admission_reports_queued_not_running(self, monkeypatch):
        """The defect: a turn still behind others in the FIFO was published as ``running``."""
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("settled"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        assert adapter.published[0] == "queued"

    @pytest.mark.asyncio
    async def test_a_claimed_admission_reports_running(self, monkeypatch):
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("settled"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "claimed", "delivery_id": "d1"}, _api_server=None)

        assert adapter.published[0] == "running"

    @pytest.mark.asyncio
    async def test_the_status_follows_the_receipt_while_the_wait_is_in_flight(self, monkeypatch):
        """A queued turn the owner later claims must stop reporting ``queued`` when it starts."""
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(
            bot_chat, "await_live_delivery", _settles_at("settled", "queued", "queued", "claimed"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        # Repeated identical polls publish once: the run status is rewritten on change, not per poll.
        assert adapter.published == ["queued", "running", "completed"]

    @pytest.mark.asyncio
    async def test_the_admission_id_is_surfaced_beside_the_delivery_id(self, monkeypatch):
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("settled"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile",
            {"status": "queued", "delivery_id": "d1", "admission_id": "adm-1"}, _api_server=None)

        status = adapter._run_statuses["run_live"]
        assert status["delivery_id"] == "d1"
        assert status["admission_id"] == "adm-1"

    @pytest.mark.asyncio
    async def test_a_record_without_an_admission_id_does_not_invent_one(self, monkeypatch):
        """The legacy owner-mailbox lane carries no admission id; the field stays absent."""
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("settled"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        assert "admission_id" not in adapter._run_statuses["run_live"]

    @pytest.mark.asyncio
    async def test_a_settled_receipt_still_completes_the_run(self, monkeypatch):
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("settled", "claimed"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        status = adapter._run_statuses["run_live"]
        assert status["status"] == "completed"
        assert status["output"] == "answered"

    @pytest.mark.asyncio
    async def test_a_failed_receipt_still_fails_the_run(self, monkeypatch):
        adapter, run = _FakeAdapter(), _launch()
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("failed"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        assert adapter._run_statuses["run_live"]["status"] == "failed"


class TestReportingNeverDecidesTheRun:
    """A progress callback that raises is logged and the run carries on.

    ``notify_progress`` holds that for every re-read of the receipt inside the wait, through
    both doors. The publish that happens BEFORE the wait is the same callback and must answer
    to the same rule: a wedged status store is not a reason to fail the caller's turn.
    """

    @pytest.mark.asyncio
    async def test_a_failing_first_publish_does_not_fail_the_run(self, monkeypatch):
        adapter, run = _FakeAdapter(), _launch()
        adapter.fail_next_publish = True
        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_at("settled"))

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        status = adapter._run_statuses["run_live"]
        assert status["status"] == "completed"
        assert status["output"] == "answered"


class TestStopKeepsTheRunStatus:
    """``/stop`` publishes ``stopping``; a poll that lands after it must not walk that back.

    The receipt is the truth about the DELIVERY, never about a control-plane decision already
    taken on the RUN. A stop that lands in the same half-second the owner claims the admission
    would otherwise read to a poller as a turn that started after it was stopped.
    """

    @pytest.mark.asyncio
    async def test_a_claim_after_a_stop_does_not_republish_running(self, monkeypatch):
        adapter, run = _FakeAdapter(), _launch()

        async def _stopped_mid_wait(adapter_, home, record, timeout, *, should_stop=None, on_record=None):
            on_record({**record, "status": "queued"})
            # What _handle_stop_run does to a live-owner run: publish "stopping", then let the
            # wait observe should_stop on its next pass.
            adapter_._set_run_status(run.run_id, "stopping", last_event="run.stopping")
            adapter_._stopping_run_ids.add(run.run_id)
            on_record({**record, "status": "claimed"})  # the owner claimed it as the stop landed
            return {**record, "status": "claimed"}

        monkeypatch.setattr(bot_chat, "await_live_delivery", _stopped_mid_wait)

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)

        assert "running" not in adapter.published
        assert adapter.published[-1] == "cancelled"

    @pytest.mark.asyncio
    async def test_a_terminal_run_is_not_reopened_by_a_late_poll(self, monkeypatch):
        """The same invariant on the terminal side: ``_finish`` owns the terminal word.

        The current call graph never delivers a poll after ``_finish`` (the wait has returned by
        then), so this pins the guard rather than reproducing a live defect — but the publisher
        must not be the thing that keeps it closed.
        """
        adapter, run = _FakeAdapter(), _launch()
        late_poll: list = []

        async def _settles_keeping_the_callback(adapter_, home, record, timeout, *, should_stop=None, on_record=None):
            late_poll.append(on_record)
            return {**record, "status": "settled", "reply": "answered"}

        monkeypatch.setattr(bot_chat, "await_live_delivery", _settles_keeping_the_callback)

        await runs._execute_run_via_live_owner(
            adapter, run, "/profile", {"status": "queued", "delivery_id": "d1"}, _api_server=None)
        late_poll[0]({"status": "claimed", "delivery_id": "d1"})  # a poll still in flight at settle

        assert adapter._run_statuses["run_live"]["status"] == "completed"


class TestAcceptedResponse:
    @pytest.mark.asyncio
    async def test_the_202_agrees_with_the_run_status_it_stored(self):
        """``_accepted_response`` hardcoded ``started`` — a word the run vocabulary never uses —
        while the record it had just written said ``queued``, and the first poll said ``queued``
        too."""
        from gateway.platforms.api_server import (
            APIServerAdapter, cors_middleware, security_headers_middleware)

        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
        middlewares = [mw for mw in (cors_middleware, security_headers_middleware) if mw is not None]
        app = web.Application(middlewares=middlewares)
        app["api_server_adapter"] = adapter
        app.router.add_post("/v1/runs", adapter._handle_runs)
        app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)

        async with TestClient(TestServer(app)) as cli:
            with patch.object(adapter, "_create_agent") as mock_create:
                agent = MagicMock()
                agent.run_conversation.return_value = {"final_response": "done"}
                agent.session_prompt_tokens = 0
                agent.session_completion_tokens = 0
                agent.session_total_tokens = 0
                mock_create.return_value = agent

                response = await cli.post("/v1/runs", json={"input": "hello"})
                accepted = await response.json()

        assert response.status == 202
        assert accepted["status"] == "queued"
