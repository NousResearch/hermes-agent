"""Failure text in ``gateway_state.json`` carries no credential, whichever path records it."""

import json
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.run_runtime import park_profile
from gateway.status import read_runtime_status, write_runtime_status
from hermes_cli import gateway_multiplex_mode
from hermes_cli.gateway import _runtime_health_lines
from tests.gateway.test_platform_reconnect import StubAdapter, _make_runner

TOKEN = "123456789:" + "AAH" + "fk3Zq9Lw" * 4
PASSWORD = "lantern7731blue"
ERROR = (f"Cannot reach https://api.telegram.org/bot{TOKEN}/getMe through "
         f"http://bob:{PASSWORD}@proxy.test:8080 (https://hook.test/in?token={PASSWORD}): connection refused")


OLD_RECORD = {
    "gateway_state": "startup_failed", "exit_reason": ERROR, "multiplex_standalone_reason": ERROR,
    "parked_profiles": {"work": ERROR},
    "platforms": {"telegram": {"state": "fatal", "error_message": ERROR}}}


def _error_texts(record):
    return (record["exit_reason"], record["multiplex_standalone_reason"], record["parked_profiles"]["work"],
            record["platforms"]["telegram"]["error_message"])


class _RaisingAdapter(StubAdapter):
    async def connect(self, *, is_reconnect: bool = False):
        raise OSError(ERROR)


def _saved(home):
    """The file itself: ``read_runtime_status`` masks too, so it cannot show what was written."""
    return json.loads((home / "gateway_state.json").read_text(encoding="utf-8"))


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
    _assert_masked(_saved(tmp_path)["platforms"]["telegram"]["error_message"])


@pytest.mark.asyncio
async def test_startup_failure_and_exit_reason_are_recorded_without_the_credential(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner, retryable = _make_runner(), []
    config = PlatformConfig(enabled=True, token="test")
    await runner._start_aggregate_connect_results(
        [(Platform.TELEGRAM, StubAdapter(), config, "exception", OSError(ERROR))], retryable, [])
    runner._update_runtime_status("startup_failed", retryable[0])
    write_runtime_status()
    status = _saved(tmp_path)
    _assert_masked(status["platforms"]["telegram"]["error_message"])
    _assert_masked(status["exit_reason"])


def test_errors_an_older_version_saved_are_masked_on_the_next_start(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "gateway_state.json").write_text(json.dumps(
        {**OLD_RECORD, "platforms": {**OLD_RECORD["platforms"], "odd": None}}))
    write_runtime_status(gateway_state="starting", reload_existing=True)
    status = _saved(tmp_path)
    for text in _error_texts(status):
        _assert_masked(text)
    assert read_runtime_status() == status  # masking what is already masked changes nothing


def test_errors_an_older_version_saved_are_masked_for_readers_before_any_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    leftover = tmp_path / "profiles" / "work" / "gateway_state.json"
    leftover.parent.mkdir(parents=True)
    for path in (tmp_path / "gateway_state.json", leftover):
        path.write_text(json.dumps(OLD_RECORD))
    for text in _error_texts(read_runtime_status(leftover)):
        _assert_masked(text)
    shown = "\n".join(_runtime_health_lines())  # what `hermes gateway status` prints
    _assert_masked(shown)
    assert _saved(tmp_path) == OLD_RECORD  # reading never rewrites the file


@pytest.mark.parametrize("padding", [0, 500 - len("https://api.telegram.org/bot") - 20], ids=["whole", "cut-inside-token"])
def test_park_reason_is_recorded_without_the_credential(monkeypatch, tmp_path, padding):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = SimpleNamespace(session_runtime_descriptor={})
    park_profile(runner, "work", " " * padding + f"https://api.telegram.org/bot{TOKEN}/getMe: connection refused")
    for parked in (runner.session_runtime_descriptor["parked_profiles"], _saved(tmp_path)["parked_profiles"]):
        assert "AAHfk" not in parked["work"] and "api.telegram.org" in parked["work"], parked
        assert len(parked["work"]) <= 500


def test_park_and_standalone_reasons_are_masked_by_the_writer(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.status.owns_gateway_runtime_lock", lambda: True)
    write_runtime_status(parked_profiles={"work": ERROR})
    gateway_multiplex_mode.record_multiplex_decision(gateway_multiplex_mode.MultiplexDecision(False, "guard", ERROR))
    _assert_masked(_saved(tmp_path)["parked_profiles"]["work"])
    _assert_masked(_saved(tmp_path)["multiplex_standalone_reason"])
    gateway_multiplex_mode.record_multiplex_decision(gateway_multiplex_mode.MultiplexDecision(True, "config"))
    assert _saved(tmp_path)["multiplex_standalone_reason"] is None


def test_clearing_an_error_still_clears_it(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    write_runtime_status(platform="telegram", platform_state="retrying", error_message="Account +15551234567 is not registered")
    assert read_runtime_status()["platforms"]["telegram"]["error_message"] == "Account +15551234567 is not registered"
    write_runtime_status(platform="telegram", platform_state="connected", error_message=None)
    assert read_runtime_status()["platforms"]["telegram"]["error_message"] is None
