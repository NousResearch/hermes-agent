"""Opt-in webhook script failures are retryable, explicit vetoes are not."""

import asyncio
import logging
import subprocess
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH
from gateway.platforms.webhook_filters import WebhookRouteProcessor, WebhookScriptFailure
from tests.gateway.test_webhook_adapter import _create_app, _make_config
from tests.waiting import async_wait_until


def _script(tmp_path, source):
    root = tmp_path / "scripts"
    root.mkdir(exist_ok=True)
    path = root / "filter.py"
    path.write_text(source, encoding="utf-8")
    return path


@pytest.mark.parametrize("stdout", ["", "  ", "[]", "null", "false", "42", '"text"'])
def test_invalid_output_is_failure_only_with_opt_in(tmp_path, monkeypatch, stdout):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _script(tmp_path, f"print({stdout!r})\n")
    processor = WebhookRouteProcessor()
    assert processor.run_route_script("filter.py", {"x": 1}) == (False, None)
    with pytest.raises(WebhookScriptFailure):
        processor.run_route_script("filter.py", {"x": 1}, failure_is_error=True)


@pytest.mark.parametrize("source", [
    "print('[SILENT]')\n",
    "print('{\"[SILENT]\": true}')\n",
    "print('{\"__hermes_ignore__\": true}')\n",
])
def test_explicit_ignore_only_after_successful_exit(tmp_path, monkeypatch, source):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = _script(tmp_path, source)
    processor = WebhookRouteProcessor()
    assert processor.run_route_script("filter.py", {}, failure_is_error=True) == (False, None)
    path.write_text(source + "raise SystemExit(2)\n", encoding="utf-8")
    with pytest.raises(WebhookScriptFailure):
        processor.run_route_script("filter.py", {}, failure_is_error=True)
    assert processor.run_route_script("filter.py", {}) == (False, None)


def test_nonzero_stdout_cannot_transform_legacy_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _script(tmp_path, "print('{\"body\": \"should not pass\"}')\nraise SystemExit(4)\n")
    processor = WebhookRouteProcessor()
    assert processor.run_route_script("filter.py", {"body": "old"}) == (False, None)
    with pytest.raises(WebhookScriptFailure):
        processor.run_route_script("filter.py", {"body": "old"}, failure_is_error=True)


@pytest.mark.parametrize("failure_is_error", [False, True])
def test_nonzero_stderr_never_reaches_info_or_warning_logs(
        tmp_path, monkeypatch, caplog, failure_is_error):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    secret = "private-stderr-unique-marker"
    _script(tmp_path, f"import sys\nprint({secret!r}, file=sys.stderr)\n"
                      f"print('private-stdout-unique-marker')\nraise SystemExit(7)\n")
    # Even explicitly disabled redaction must not change the logging contract.
    monkeypatch.setattr("agent.redact.redact_sensitive_text", lambda value: value)
    processor = WebhookRouteProcessor()
    with caplog.at_level(logging.INFO, logger="gateway.platforms.webhook_filters"):
        if failure_is_error:
            with pytest.raises(WebhookScriptFailure):
                processor.run_route_script("filter.py", {}, failure_is_error=True)
        else:
            assert processor.run_route_script("filter.py", {}) == (False, None)
    messages = [record.getMessage() for record in caplog.records if record.levelno >= logging.INFO]
    assert any("exit code 7" in message for message in messages)
    assert all(secret not in message and "private-stdout-unique-marker" not in message
               for message in messages)


@pytest.mark.parametrize("value", ["missing.py", "../outside.py", "", None, 42])
def test_invalid_path_is_retryable_only_when_opted_in(tmp_path, monkeypatch, value):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    processor = WebhookRouteProcessor()
    assert processor.run_route_script(value, {}) == (False, None)
    with pytest.raises(WebhookScriptFailure):
        processor.run_route_script(value, {}, failure_is_error=True)


def test_start_failure_and_timeout_are_retryable(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _script(tmp_path, "print('{}')\n")
    processor = WebhookRouteProcessor()
    for error in (OSError("failed to start"), subprocess.TimeoutExpired("python", 1)):
        with patch("gateway.platforms.webhook_filters.subprocess.run", side_effect=error):
            assert processor.run_route_script("filter.py", {}) == (False, None)
            with pytest.raises(WebhookScriptFailure):
                processor.run_route_script("filter.py", {}, failure_is_error=True)


@pytest.mark.parametrize("stdout,expected", [
    ('{"body":"changed"}', {"body": "changed"}),
    ("plain text", {"body": "old", "script_output": "plain text"}),
])
def test_transforms_still_work(tmp_path, monkeypatch, stdout, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _script(tmp_path, f"print({stdout!r})\n")
    assert WebhookRouteProcessor().run_route_script(
        "filter.py", {"body": "old"}, failure_is_error=True) == (True, expected)


@pytest.mark.asyncio
async def test_http_failure_retries_same_delivery_without_reserving_id(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = _script(tmp_path, "print('[SILENT]')\nraise SystemExit(3)\n")
    route = {"secret": _INSECURE_NO_AUTH, "script": "filter.py",
             "script_failure_is_error": True, "prompt": "Task: {body}"}
    adapter = WebhookAdapter(_make_config(routes={"test": route}))
    captured = []

    async def capture(event):
        captured.append(event)

    adapter.handle_message = capture
    headers = {"X-GitHub-Delivery": "retry-same-id"}
    async with TestClient(TestServer(_create_app(adapter))) as cli:
        for _ in range(2):
            response = await cli.post("/webhooks/test", json={"body": "old"}, headers=headers)
            assert response.status == 503
            assert (await response.json())["error"] == "Webhook script unavailable; retry this delivery"
            assert adapter._seen_deliveries == {}
            assert adapter._delivery_info == {}
        assert not captured
        path.write_text("print('{\"body\": \"changed\"}')\n", encoding="utf-8")
        response = await cli.post("/webhooks/test", json={"body": "old"}, headers=headers)
        assert response.status == 202
        await async_wait_until(lambda: captured, what="script-retried delivery")
        assert captured[0].text == "Task: changed"
        duplicate = await cli.post("/webhooks/test", json={"body": "old"}, headers=headers)
        assert duplicate.status == 200
        assert (await duplicate.json())["status"] == "duplicate"
    assert len(captured) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_in,source,expected", [
    (False, "raise SystemExit(1)\n", 200),
    (False, "print('')\n", 200),
    (True, "print('[SILENT]')\n", 200),
    (True, "print('{\"__hermes_ignore__\": true}')\n", 200),
    (True, "print('')\n", 503),
])
async def test_http_legacy_and_explicit_ignore(tmp_path, monkeypatch, opt_in, source, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _script(tmp_path, source)
    route = {"secret": _INSECURE_NO_AUTH, "script": "filter.py", "prompt": "test"}
    if opt_in:
        route["script_failure_is_error"] = True
    adapter = WebhookAdapter(_make_config(routes={"test": route}))
    async with TestClient(TestServer(_create_app(adapter))) as cli:
        response = await cli.post("/webhooks/test", json={"x": 1})
        assert response.status == expected
        if expected == 200:
            assert (await response.json())["status"] == "ignored"
