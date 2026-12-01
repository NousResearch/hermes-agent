"""``GET /v1/deliveries/{delivery_id}`` — the handle a peer already holds becomes answerable.

``delivery_id`` is minted in ``api_server_bot_chat.admit_peer_turn`` and handed back in three
responses (``peer dm``'s 200 and 202, and a ``peer run``'s status), but nothing ever consumed it:
``grep -rn deliveries gateway/platforms/api_server.py`` returned zero matches. A cross-machine
sender held an identifier it could not ask a single question about.

``tools/bot_delivery_status.py`` already answers exactly this question for the LOCAL fleet. These
tests pin the HTTP route to that same vocabulary (``queued`` / ``working`` / ``waiting_on_you`` /
``claimed`` / ``failed``), to a state-only payload, and to refusing a delivery whose receipt names
a different author.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import api_server_deliveries as deliveries
from gateway.platforms.api_server import (
    _CAPABILITY_ENDPOINTS, _STATIC_FEATURE_FLAGS, APIServerAdapter)

SENDER = "bot:workstation/alice"
OTHER = "bot:workstation/mallory"
DELIVERY_ID = "a" * 32
ROUTE = "/v1/deliveries/{delivery_id}"


def _receipt(home, delivery_id=DELIVERY_ID, **fields) -> dict:
    """Write one delivery receipt into *home*, as the owner's mailbox does."""
    record = {"delivery_id": delivery_id, "status": "queued",
              "author": {"id": SENDER, "name": "alice", "is_bot": True},
              "message": "Message from alice: the secret plan", **fields}
    root = home / "runtime" / "bot_live_delivery"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{delivery_id}.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def _live(admission_status=None, waiting_on=None):
    return lambda _name, _home, _record: (admission_status, waiting_on)


def _read(home, author_id=SENDER, delivery_id=DELIVERY_ID, **kwargs):
    return deliveries.read_delivery_state(home, delivery_id, author_id, **kwargs)


class TestStateVocabulary:
    """Only words ``tools.bot_delivery_status`` already uses; nothing invented."""

    def test_a_queued_admission_reads_queued(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        assert _read(tmp_path, live_state=_live("queued"))["state"] == "queued"

    def test_a_started_admission_reads_working(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        assert _read(tmp_path, live_state=_live("started"))["state"] == "working"

    def test_an_open_prompt_reads_waiting_on_you(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        payload = _read(tmp_path, live_state=_live("started", "clarify"))
        assert payload["state"] == "waiting_on_you"
        assert payload["waiting_on"] == "clarify"

    def test_a_failed_receipt_reads_failed(self, tmp_path):
        _receipt(tmp_path, status="failed", reason="queue_full", admission_id="adm-1")
        assert _read(tmp_path, live_state=_live(None))["state"] == "failed"

    def test_a_settled_receipt_reads_settled(self, tmp_path):
        """``delivery_state`` drops a settled receipt off the local strip (None); a remote sender
        still needs the terminal answer, so the receipt's own word is echoed."""
        _receipt(tmp_path, status="settled", reply="the answer", admission_id="adm-1")
        assert _read(tmp_path, live_state=_live("terminal"))["state"] == "settled"

    def test_every_state_is_in_the_published_vocabulary(self, tmp_path):
        seen = set()
        for status, admission, waiting in (
                ("queued", "queued", None), ("queued", "started", None),
                ("queued", "started", "approval"), ("claimed", "terminal", None),
                ("failed", None, None), ("settled", "terminal", None)):
            _receipt(tmp_path, status=status, admission_id="adm-1")
            seen.add(_read(tmp_path, live_state=_live(admission, waiting))["state"])
        assert seen <= deliveries.DELIVERY_STATES


class TestNoContentLeaks:
    def test_the_payload_carries_no_message_or_reply(self, tmp_path):
        _receipt(tmp_path, status="settled", reply="the answer", admission_id="adm-1")
        payload = _read(tmp_path, live_state=_live("terminal"))
        assert "message" not in payload and "reply" not in payload
        assert "the answer" not in json.dumps(payload)
        assert "secret plan" not in json.dumps(payload)

    def test_the_payload_is_exactly_the_documented_shape(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        payload = _read(tmp_path, live_state=_live("queued"))
        assert set(payload) == {"delivery_id", "state", "admission_id", "queue_position",
                                "since", "waiting_on"}


class TestAuthorScoping:
    def test_another_authors_delivery_is_not_exposed(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        assert _read(tmp_path, author_id=OTHER, live_state=_live("queued")) is None

    def test_an_unnamed_requester_is_not_exposed(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        assert _read(tmp_path, author_id="", live_state=_live("queued")) is None

    def test_a_receipt_without_an_author_is_not_exposed(self, tmp_path):
        """No author on the receipt means no identity to match: it is never handed out."""
        _receipt(tmp_path, author=None, admission_id="adm-1")
        assert _read(tmp_path, live_state=_live("queued")) is None

    def test_an_unknown_delivery_reads_the_same_as_a_refused_one(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        assert _read(tmp_path, delivery_id="b" * 32, live_state=_live("queued")) is None


class TestLegacyReceipts:
    def test_a_receipt_without_an_admission_still_reports_a_state(self, tmp_path):
        """The legacy no-authority owner mailbox writes no admission id at all."""
        _receipt(tmp_path)
        payload = _read(tmp_path, live_state=_live("queued"))
        assert payload["state"] == "queued"
        assert payload["admission_id"] is None
        assert payload["queue_position"] is None

    def test_a_legacy_claimed_receipt_reads_claimed(self, tmp_path):
        _receipt(tmp_path, status="claimed")
        assert _read(tmp_path)["state"] == "claimed"


class TestRoute:
    def _app(self, adapter):
        app = web.Application()
        app["api_server_adapter"] = adapter
        app.router.add_get(ROUTE, adapter._handle_get_delivery)
        return app

    async def _get(self, tmp_path, query):
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
        with patch.object(deliveries, "_profile_home", AsyncMock(return_value=tmp_path)), \
                patch.object(deliveries, "_request_live_state", return_value=_live("queued")):
            async with TestClient(TestServer(self._app(adapter))) as cli:
                response = await cli.get(f"/v1/deliveries/{DELIVERY_ID}{query}")
                return response.status, await response.json()

    @pytest.mark.asyncio
    async def test_the_route_answers_with_a_state(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        status, payload = await self._get(tmp_path, f"?author_id={SENDER}")
        assert status == 200
        assert payload["state"] in deliveries.DELIVERY_STATES
        assert payload["delivery_id"] == DELIVERY_ID

    @pytest.mark.asyncio
    async def test_a_request_without_an_author_is_refused(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        status, payload = await self._get(tmp_path, "")
        assert status == 400
        assert payload["error"]["code"] == "invalid_params"

    @pytest.mark.asyncio
    async def test_another_authors_delivery_is_404(self, tmp_path):
        _receipt(tmp_path, admission_id="adm-1")
        status, _ = await self._get(tmp_path, f"?author_id={OTHER}")
        assert status == 404

    @pytest.mark.asyncio
    async def test_an_unknown_delivery_is_404(self, tmp_path):
        status, _ = await self._get(tmp_path, f"?author_id={SENDER}")
        assert status == 404

    @pytest.mark.asyncio
    async def test_a_malformed_delivery_id_is_404_not_500(self, tmp_path):
        """``bot_live_delivery._delivery_id`` raises on anything but 32-64 lowercase hex."""
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
        with patch.object(deliveries, "_profile_home", AsyncMock(return_value=tmp_path)):
            async with TestClient(TestServer(self._app(adapter))) as cli:
                response = await cli.get(f"/v1/deliveries/NOT-HEX?author_id={SENDER}")
        assert response.status == 404


class TestCapability:
    def test_the_route_is_registered(self):
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
        assert ("GET", ROUTE) in [(method, path) for method, path, _ in adapter._http_route_table()]

    def test_the_capability_is_advertised(self):
        """A peer without the route degrades gracefully by reading /v1/capabilities, the way
        ``hermes_cli.subcommands.peer._peer_run_durability`` already does for idempotency."""
        assert _STATIC_FEATURE_FLAGS["delivery_status"] is True
        assert ("delivery_status", ("GET", ROUTE, "delivery_status")) in _CAPABILITY_ENDPOINTS
