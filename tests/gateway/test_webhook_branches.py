"""Signed webhook workflows evaluate a single branch before durable agent admission."""
import hashlib
import json
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tests.gateway.test_webhook_adapter import _create_app, _github_signature, _make_adapter


pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")
_SIGNING_SECRET = "test-only-support-key"


def _test_route(*branches, **settings):
    return {"secret": _SIGNING_SECRET, "signature": "github", "branches": list(branches), **settings}


async def _post(client, body, delivery="event-1", *, signed=True, path="/webhooks/support"):
    headers = {"Content-Type": "application/json", "X-GitHub-Delivery": delivery}
    if signed:
        headers["X-Hub-Signature-256"] = _github_signature(body, _SIGNING_SECRET)
    return await client.post(path, data=body, headers=headers)


@pytest.mark.asyncio
async def test_first_match_uses_transformed_payload_and_retains_the_delivery_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "normalize.py").write_text(
        "import json, sys\n"
        "event = json.load(sys.stdin)\n"
        "print(json.dumps({'kind': 'incident', 'title': event['title'].upper()}))\n",
        encoding="utf-8",
    )
    match = {"field": "payload.kind", "equals": "incident"}
    adapter = _make_adapter(
        routes={"support": _test_route(
            {"when": match, "prompt": "Triage {title}"},
            {"when": match, "prompt": "Second match {title}"},
            {"prompt": "Fallback {title}"},
            script="normalize.py",
        )},
    )
    adapter.handle_message = AsyncMock()
    async with TestClient(TestServer(_create_app(adapter))) as client:
        body = b'{"kind":"ignored","title":"outage"}'
        unauthorized = await _post(client, body, signed=False)
        assert unauthorized.status == 404
        response = await _post(client, body)
        assert response.status == 202, await response.text()
        duplicate = await _post(client, body)
        assert duplicate.status == 200
        assert (await duplicate.json())["status"] == "duplicate"

    event = adapter.handle_message.call_args.args[0]
    adapter.handle_message.assert_awaited_once()
    assert event.text == "Triage OUTAGE"
    assert event.message_id == "sha256:" + hashlib.sha256(body).hexdigest()
    assert event.raw_message == {"kind": "incident", "title": "OUTAGE"}


@pytest.mark.asyncio
async def test_skip_unmatched_and_legacy_routes_have_distinct_outcomes():
    adapter = _make_adapter(
        routes={
            "support": _test_route(
                {"when": {"field": "payload.kind", "equals": "duplicate"}, "skip": True},
                {"when": {"field": "payload.kind", "equals": "incident"}, "prompt": "Triage {title}"},
            ),
            "legacy": {"secret": _SIGNING_SECRET, "signature": "github", "prompt": "Legacy {kind}"},
            "fallback": _test_route(
                {"when": {"field": "payload.kind", "equals": "incident"}, "prompt": "Triage {title}"},
                {"prompt": "Fallback {kind}"},
            ),
        },
    )
    adapter.handle_message = AsyncMock()
    async with TestClient(TestServer(_create_app(adapter))) as client:
        for body, delivery in [(b'{"kind":"duplicate"}', "skip"), (b'{"kind":"note"}', "unmatched")]:
            response = await _post(client, body, delivery)
            assert response.status == 200
            assert await response.json() == {"status": "ignored", "reason": "branch", "route": "support"}
        adapter.handle_message.assert_not_awaited()

        for path in ("/webhooks/legacy", "/webhooks/fallback"):
            response = await _post(client, b'{"kind":"note"}', "same-id", path=path)
            assert response.status == 202, await response.text()

    assert [call.args[0].text for call in adapter.handle_message.await_args_list] == ["Legacy note", "Fallback note"]


@pytest.mark.parametrize("route", [
    _test_route({"prompt": "fallback"}, {"when": {"field": "kind", "exists": True}, "prompt": "unreachable"}),
    _test_route({"when": {"not": {"typo": True}}, "prompt": "bad predicate"}),
    _test_route({"when": {"field": "kind", "equals": "test"}, "profile": "another", "prompt": "wrong scope"}),
    _test_route({"skip": False}),
    _test_route({"prompt": "agent"}, cron_job="job"),
    _test_route({"prompt": "agent"}, prompt="ambiguous fallback"),
    _test_route(),
])
def test_invalid_static_branch_configuration_is_rejected(route):
    with pytest.raises(ValueError, match="branches"):
        _make_adapter(routes={"support": route})


@pytest.mark.asyncio
async def test_dynamic_subscriptions_cannot_enable_branching(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    subscription = _test_route({"prompt": "must never run"})
    (tmp_path / "webhook_subscriptions.json").write_text(
        json.dumps({"support": subscription}), encoding="utf-8",
    )
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    async with TestClient(TestServer(_create_app(adapter))) as client:
        response = await _post(client, b'{"kind":"incident"}')
        assert response.status == 404
    adapter.handle_message.assert_not_awaited()
