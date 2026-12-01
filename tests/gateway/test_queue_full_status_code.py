"""One refusal, one answer: a full admission FIFO (``queue_full``) is a 429 rate limit.

``AuthorityRefusal('queue_full')`` reaches a sender as two different HTTP codes depending on which
door the turn came through:

* ``hermes peer dm`` (``_answer_through_live_bot_chat``) wraps it into a failed receipt and
  hardcodes **502**;
* ``POST /v1/runs`` (``store_error_response``) has no table entry for it and falls through to
  **409**.

Neither says "wait and send it again". 502 in particular reads as "this peer is broken" to reverse
proxies (circuit breakers) and to the OpenAI/Anthropic SDKs (auto-retry), which is the opposite of
what a full queue wants; 409 says "resending will not help".

The answer this pins is the one the gateway already gives for its other "you are asking too fast"
refusal, the ``max_concurrent_runs`` cap in ``_concurrency_limited_response``: **429**, error type
``rate_limit_error``, and a ``Retry-After`` header. Anything less than all three leaves an SDK
unable to recognise the refusal as a rate limit.

Nothing else moves. ``TestPeerDmLaneScopeGuard`` walks every reason that lane can answer with and
pins each one to the 502 it answers today.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, _openai_error
from gateway.platforms.api_server_authority_runs import _STORE_ERROR_STATUS, store_error_response
from gateway.session_bot import _OWNER_STATE_REFUSALS
from persistence import AuthorityRefusal

# Every reason a refused peer-DM receipt can carry, so the scope guard below cannot miss one:
# the reasons the shared /v1/runs table names, the owner-state refusals ``gateway.session_bot``
# re-raises, the rest of the store's documented vocabulary (``persistence/core/errors.py``), the
# two this lane synthesises itself (``api_server_bot_chat._refusal``), the turn-level
# ``context_overflow``, and the receipt statuses a record with no ``reason`` falls back to.
_PEER_DM_REASONS = sorted(
    set(_STORE_ERROR_STATUS)
    | set(_OWNER_STATE_REFUSALS)
    | {'admission_conflict', 'admission_queued', 'admission_started', 'invalid_params',
       'ownership_conflict', 'permission_denied', 'producer_not_started', 'profile_mismatch',
       'revision_conflict', 'session_idle', 'unknown_execution', 'unsupported_producer',
       'worker_not_live'}
    | {'bot_chat_unbound', 'bot_chat_not_local', 'context_overflow'}
    | {'failed', 'cancelled', 'ambiguous'}
)


def _adapter() -> APIServerAdapter:
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


def _chat_ctx() -> dict:
    return {"session_id": "local-bot-chat", "user_message": "hi",
            "gateway_session_key": None, "run_kwargs": {}}


async def _peer_dm_answer(record: dict):
    """``_answer_through_live_bot_chat`` on a receipt the live owner refused."""
    adapter = _adapter()
    adapter._admit_to_live_bot_chat = AsyncMock(return_value=(SimpleNamespace(), record))
    adapter._await_live_bot_chat_receipt = AsyncMock(return_value=record)
    return await adapter._answer_through_live_bot_chat(_chat_ctx())


def _refused(reason: str) -> dict:
    return {"status": "failed", "delivery_id": "d1", "reason": reason,
            "error": f"Bot Chat admission refused: {reason}"}


class TestPeerDmLane:
    """``hermes peer dm`` into a Bot Chat whose owner holds it live."""

    @pytest.mark.asyncio
    async def test_queue_full_is_a_429_not_a_502(self):
        assert (await _peer_dm_answer(_refused("queue_full"))).status == 429

    @pytest.mark.asyncio
    async def test_queue_full_is_typed_as_a_rate_limit(self):
        """``invalid_request_error`` would leave an SDK treating a full queue as a bad request."""
        response = await _peer_dm_answer(_refused("queue_full"))
        assert json.loads(response.body)["error"]["type"] == "rate_limit_error"

    @pytest.mark.asyncio
    async def test_queue_full_says_how_long_to_wait(self):
        assert (await _peer_dm_answer(_refused("queue_full"))).headers.get("Retry-After") == "1"

    @pytest.mark.asyncio
    async def test_the_refusal_code_still_names_the_full_queue(self):
        """``code`` stays the reason, as it is on every other refusal this lane answers: it is
        what tells a full FIFO apart from the concurrent-run cap's ``rate_limit_exceeded``."""
        response = await _peer_dm_answer(_refused("queue_full"))
        assert json.loads(response.body)["error"]["code"] == "queue_full"

    @pytest.mark.asyncio
    async def test_the_session_headers_survive(self):
        response = await _peer_dm_answer(_refused("queue_full"))
        assert response.headers.get("X-Hermes-Session-Id") == "local-bot-chat"

    @pytest.mark.asyncio
    async def test_a_settled_receipt_is_untouched(self):
        response = await _peer_dm_answer({"status": "settled", "delivery_id": "d1", "reply": "pong"})
        assert response.status == 200

    @pytest.mark.asyncio
    async def test_a_still_queued_receipt_is_untouched(self):
        assert (await _peer_dm_answer({"status": "queued", "delivery_id": "d1"})).status == 202


class TestPeerDmLaneScopeGuard:
    """Only ``queue_full`` moves.

    Re-aligning this lane's other refusals with the /v1/runs table would also be a breaking change
    — ``invalid_params`` to 400, ``runtime_draining`` and ``storage_unavailable`` to 503 — and it
    is not this one. Every reason keeps the 502 it answers today.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", [r for r in _PEER_DM_REASONS if r != "queue_full"])
    async def test_every_other_reason_keeps_its_502(self, reason):
        response = await _peer_dm_answer(_refused(reason))
        assert response.status == 502
        assert "Retry-After" not in response.headers
        assert json.loads(response.body)["error"]["type"] == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_a_receipt_with_no_reason_falls_back_to_its_status(self):
        response = await _peer_dm_answer({"status": "failed", "delivery_id": "d1"})
        assert response.status == 502
        assert json.loads(response.body)["error"]["code"] == "failed"


class TestAuthorityRunsLane:
    """``POST /v1/runs`` and the run controls (``store_error_response``)."""

    def test_queue_full_is_a_429_not_a_409(self):
        assert store_error_response(_openai_error, AuthorityRefusal("queue_full")).status == 429

    def test_queue_full_is_typed_as_a_rate_limit(self):
        response = store_error_response(_openai_error, AuthorityRefusal("queue_full"))
        assert json.loads(response.body)["error"]["type"] == "rate_limit_error"

    def test_queue_full_says_how_long_to_wait(self):
        response = store_error_response(_openai_error, AuthorityRefusal("queue_full"))
        assert response.headers.get("Retry-After") == "1"

    @pytest.mark.parametrize(
        ("reason", "status"),
        [("invalid_params", 400), ("runtime_draining", 503), ("storage_unavailable", 503),
         ("chain_moved", 503), ("permission_denied", 409), ("not_found", 409),
         ("stale_generation", 409), ("admission_conflict", 409)],
    )
    def test_every_other_reason_keeps_its_documented_code(self, reason, status):
        response = store_error_response(_openai_error, AuthorityRefusal(reason))
        assert response.status == status
        assert json.loads(response.body)["error"]["type"] == "invalid_request_error"

    def test_a_503_still_says_how_long_to_wait(self):
        response = store_error_response(_openai_error, AuthorityRefusal("runtime_draining"))
        assert response.headers.get("Retry-After") == "1"

    def test_admission_queued_stays_a_non_retryable_503(self):
        response = store_error_response(_openai_error, AuthorityRefusal("admission_queued"))
        assert response.status == 503
        assert response.headers.get("x-should-retry") == "false"
        assert "Retry-After" not in response.headers


def test_the_two_rate_limits_agree():
    """The concurrent-run cap already answers "you are asking too fast" — a full FIFO must look
    the same to a client, or an SDK's rate-limit handling only fires for one of them."""
    adapter = _adapter()
    adapter._max_concurrent_runs = 1
    adapter.active_agent_work_count = lambda: 5
    cap = adapter._concurrency_limited_response()
    queue_full = store_error_response(_openai_error, AuthorityRefusal("queue_full"))

    assert cap.status == queue_full.status == 429
    assert (json.loads(cap.body)["error"]["type"]
            == json.loads(queue_full.body)["error"]["type"] == "rate_limit_error")
    assert cap.headers["Retry-After"] == queue_full.headers["Retry-After"] == "1"
