"""A retiring profile refuses an API admission with a retryable 503 (Retry-After), never a conflict."""
import pytest

from tests.gateway.test_api_unknown_resolution import _AUTH_HEADERS, _close_fixture, _restarted_api_runs


@pytest.mark.asyncio
async def test_retiring_profile_refusal_is_a_retryable_503(tmp_path, monkeypatch):
    client, adapters, store, owner, _unknown, _follower, _executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch))
    try:
        # A retiring (hot-unserved) profile refuses after the entry drain check: retry later, not a conflict.
        owner.retiring = True
        refused = await client.post("/v1/runs", json={"input": "LATER", "session_id": "api-session"},
                                    headers={**_AUTH_HEADERS, "Idempotency-Key": "retiring-run"})
        assert refused.status == 503, await refused.text()
        assert (await refused.json())["error"]["code"] == "runtime_draining"
        assert refused.headers.get("Retry-After")
    finally:
        owner.retiring = False
        await _close_fixture(client, adapters, store, tasks)
