"""Failure text in ``gateway_state.json`` carries no credential, whichever path records it."""

import json

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.status import read_runtime_status, write_runtime_status
from tests.gateway.test_platform_reconnect import StubAdapter, _make_runner

TOKEN = "123456789:" + "AAH" + "fk3Zq9Lw" * 4
PASSWORD = "lantern7731blue"
ERROR = (f"Cannot reach https://api.telegram.org/bot{TOKEN}/getMe through "
         f"http://bob:{PASSWORD}@proxy.test:8080 (https://hook.test/in?token={PASSWORD}): connection refused")


class _RaisingAdapter(StubAdapter):
    async def connect(self, *, is_reconnect: bool = False):
        raise OSError(ERROR)


def _assert_masked(text):
    assert TOKEN not in text and PASSWORD not in text, text
    assert "connection refused" in text and "proxy.test:8080" in text, text


@pytest.mark.asyncio
@pytest.mark.parametrize("make_adapter", [
    _RaisingAdapter, lambda: StubAdapter(fatal_error=ERROR), lambda: StubAdapter(fatal_error=ERROR, fatal_retryable=False),
], ids=["raised", "fatal-retryable", "fatal"])
async def test_reconnect_failure_is_recorded_without_the_credential(monkeypatch, tmp_path, make_adapter):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _make_runner()
    runner._create_adapter = lambda *_a, **_k: make_adapter()
    runner._failed_platforms[Platform.TELEGRAM] = {
        "config": PlatformConfig(enabled=True, token="test"), "attempts": 0, "next_retry": 0}
    await runner._reconnect_failed_platform(Platform.TELEGRAM, now=float("inf"))
    write_runtime_status()  # waits for the background writer
    _assert_masked(read_runtime_status()["platforms"]["telegram"]["error_message"])


@pytest.mark.asyncio
async def test_startup_failure_and_exit_reason_are_recorded_without_the_credential(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner, retryable = _make_runner(), []
    config = PlatformConfig(enabled=True, token="test")
    await runner._start_aggregate_connect_results(
        [(Platform.TELEGRAM, StubAdapter(), config, "exception", OSError(ERROR))], retryable, [])
    runner._update_runtime_status("startup_failed", retryable[0])
    write_runtime_status()
    status = read_runtime_status()
    _assert_masked(status["platforms"]["telegram"]["error_message"])
    _assert_masked(status["exit_reason"])


def test_errors_an_older_version_saved_are_masked_on_the_next_start(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "gateway_state.json").write_text(json.dumps({
        "exit_reason": ERROR, "platforms": {"telegram": {"state": "retrying", "error_message": ERROR}, "odd": None}}))
    write_runtime_status(gateway_state="starting", reload_existing=True)
    status = read_runtime_status()
    _assert_masked(status["platforms"]["telegram"]["error_message"])
    _assert_masked(status["exit_reason"])


def test_clearing_an_error_still_clears_it(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    write_runtime_status(platform="telegram", platform_state="retrying", error_message="Account +15551234567 is not registered")
    assert read_runtime_status()["platforms"]["telegram"]["error_message"] == "Account +15551234567 is not registered"
    write_runtime_status(platform="telegram", platform_state="connected", error_message=None)
    assert read_runtime_status()["platforms"]["telegram"]["error_message"] is None
