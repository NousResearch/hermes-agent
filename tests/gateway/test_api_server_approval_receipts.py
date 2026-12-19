"""Lifecycle of keyed approval receipts at the adapter boundary."""

import asyncio
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from gateway.platforms import api_server, api_server_run_admissions as admissions, api_server_runs


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [OSError, asyncio.CancelledError])
@pytest.mark.parametrize("after_dispatch", [False, True])
async def test_interrupted_approval_keeps_only_dispatched_receipt(monkeypatch, failure, after_dispatch):
    adapter = SimpleNamespace(_run_admissions=admissions.ApprovalAdmissions(),
                              _run_idempotency_scope=lambda request: "fixture",
                              _room_grant_token=lambda request: None,
                              gateway_runner=SimpleNamespace(session_authority=object()))
    request = make_mocked_request("POST", "/", headers={"Idempotency-Key": "fixture"})
    calls = 0

    async def respond(*args, on_dispatch, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            if after_dispatch:
                on_dispatch()
            raise failure()
        on_dispatch()
        return web.json_response({"resolved": 1})

    monkeypatch.setattr(api_server_runs, "_respond_authority_run", respond)
    with pytest.raises(failure):
        await admissions.approval_response(adapter, request, "run", {"choice": "once"}, _api_server=api_server)
    retry = await admissions.approval_response(adapter, request, "run", {"choice": "once"}, _api_server=api_server)
    assert (retry.status, calls) == ((409, 1) if after_dispatch else (200, 2))


def test_pending_receipt_budget_is_scoped_and_preserves_replays(monkeypatch):
    state = admissions.ApprovalAdmissions()
    monkeypatch.setattr(state, "MAX_PENDING_PER_SCOPE", 1)
    outcome, first = state.reserve("one", "first", "fp")
    assert outcome == "reserved"
    assert state.reserve("one", "second", "fp")[0] == "full"
    assert state.reserve("two", "first", "fp")[0] == "reserved"
    assert state.reserve("one", "first", "fp") == ("replay", first)
    state.complete("one", "first", first, web.json_response({"resolved": 1}))
    assert state.reserve("one", "second", "fp")[0] == "reserved"
    assert state.reserve("one", "first", "fp") == ("replay", first)


def test_completed_receipt_counts_toward_scope_budget_until_expiry(monkeypatch):
    state = admissions.ApprovalAdmissions()
    monkeypatch.setattr(state, "MAX_RECEIPTS_PER_SCOPE", 1)
    monkeypatch.setattr(admissions.time, "monotonic", lambda: 0)
    outcome, receipt = state.reserve("one", "first", "fp")
    assert outcome == "reserved"
    state.complete("one", "first", receipt, web.json_response({"resolved": 1}))

    assert state.reserve("one", "second", "fp")[0] == "full"
    assert state.reserve("one", "first", "fp") == ("replay", receipt)
    assert state.reserve("two", "first", "fp")[0] == "reserved"

    monkeypatch.setattr(admissions.time, "monotonic", lambda: state.TTL_SECONDS)
    assert state.reserve("one", "second", "fp")[0] == "reserved"


@pytest.mark.asyncio
@pytest.mark.parametrize("room", [True, False])
async def test_authority_approval_requires_text_choice(room):
    adapter = SimpleNamespace(gateway_runner=SimpleNamespace(session_authority=object()),
                              _room_grant_token=lambda request: room)
    request = make_mocked_request("POST", "/")
    result = await admissions.approval_response(adapter, request, "run", {"choice": 1}, _api_server=api_server)
    assert result.status == 400
