"""Home-channel notices for the pre-flight gateway health gate.

The gate runs headless and its durable record lives in <cron>/gateway_gate_state.json; this module
is the gateway-side half of the notice path. Tests drive a real tmp home (state file written in
the gate's own shape) against a recording runner and the real i18n catalog.
"""
import asyncio
import json
import types
from contextlib import nullcontext
from pathlib import Path

import pytest

from gateway import run as gateway_run

import gateway.cron_gateway_health_notices as GHN
import hermes_constants
from tests.waiting import async_wait_until


def _write_state(home, **over):
    state = {
        "home": str(home),
        "consecutive_skip_ticks": 3,
        "alert_open": True,
        "opened_at": "2026-01-01T00:00:00",
        "last_skip_at": "2026-01-01T00:00:00",
        "last_verdict": "unreachable",
        "last_reason": "gateway_unreachable_absent",
        "skipped_job_ids": ["job-a", "job-b"],
        "last_episode": None,
    }
    state.update(over)
    cron_dir = Path(home) / "cron"
    cron_dir.mkdir(parents=True, exist_ok=True)
    (cron_dir / "gateway_gate_state.json").write_text(json.dumps(state), encoding="utf-8")


def _home_channel():
    return types.SimpleNamespace(
        chat_id="chat-1", thread_id=None, user_id=None, scope_id=None,
    )


def _transport_stub():
    return types.SimpleNamespace(is_relay=False, adapter=object())


def _runner(sent_records, served_homes=None, launch_home=None):
    runner = types.SimpleNamespace(_served_profile_homes=served_homes or {})

    home_channel = _home_channel()
    transport = _transport_stub()

    def _transports():
        # One home channel per served profile, matching runner._served_home_channel_transports.
        yield None, "telegram", None, home_channel, transport
        for profile in sorted(getattr(runner, "_served_profile_homes", None) or {}):
            yield profile, "telegram", None, home_channel, transport

    async def _send_home_channel_message(platform, home, transport, message, failure_fmt):
        sent_records.append((home.chat_id, message))
        return True

    runner._served_home_channel_transports = _transports
    runner._send_home_channel_message = _send_home_channel_message
    return runner


def _patch_launch_home(monkeypatch, home):
    monkeypatch.setattr(hermes_constants, "get_routing_process_hermes_home", lambda: home)
    monkeypatch.setattr(
        gateway_run, "_async_profile_runtime_scope", lambda home: nullcontext()
    )

    async def fake_present(present, *, platform, diagnostic=True, user_config=None):
        await present()
        return True

    monkeypatch.setattr("gateway.warning_notifications.present_notification", fake_present)


def _install_and_collect(monkeypatch, runner, tmp_path, home):
    _patch_launch_home(monkeypatch, home)
    install_module = GHN.install_gateway_health_notices
    loop = asyncio.get_running_loop()
    install_module(runner, loop)
    task = getattr(runner, "_gateway_health_watch_task", None)
    return task


def _cancel_watch_task(runner):
    task = getattr(runner, "_gateway_health_watch_task", None)
    if task is not None:
        task.cancel()


@pytest.mark.asyncio
async def test_alert_once_per_episode_and_not_again_on_later_polls(monkeypatch, tmp_path):
    monkeypatch.setattr(GHN, "_POLL_SECONDS", 0.02)
    home = tmp_path / "home"
    home.mkdir()
    _write_state(home)
    sent = []
    runner = _runner(sent)
    _install_and_collect(monkeypatch, runner, tmp_path, home)
    try:
        await async_wait_until(lambda: len(sent) >= 1, what="boot-replay alert")
        assert len(sent) == 1
        message = sent[0][1]
        assert "unreachable" in message
        assert "gateway_unreachable_absent" in message
        assert "3 consecutive skipped tick(s)" in message
        assert "job-a" in message and "job-b" in message
        assert "hermes gateway status" in message

        # The same episode must not re-fire on a later poll.
        await asyncio.sleep(0.06)  # health: allow HX013 -- verifying absence of duplicate poll notice
        assert len(sent) == 1
    finally:
        _cancel_watch_task(runner)


@pytest.mark.asyncio
async def test_recovered_notice_once_after_stability_window(monkeypatch, tmp_path):
    monkeypatch.setattr(GHN, "_RECOVERY_WINDOW_SECONDS", 0.02)
    monkeypatch.setattr(GHN, "_POLL_SECONDS", 0.02)
    home = tmp_path / "home"
    home.mkdir()
    _write_state(home)
    sent = []
    runner = _runner(sent)
    _install_and_collect(monkeypatch, runner, tmp_path, home)
    try:
        await async_wait_until(lambda: len(sent) >= 1, what="boot-replay alert")
        assert len(sent) == 1

        # The episode closes.
        _write_state(
            home,
            consecutive_skip_ticks=0,
            alert_open=False,
            opened_at=None,
            skipped_job_ids=[],
            last_episode={"skip_ticks": 3, "job_ids": ["job-a", "job-b"], "recovered_at": "2026-01-01T00:10:00"},
            last_verdict="healthy",
            last_reason="ok",
        )
        await async_wait_until(lambda: len(sent) >= 2, what="recovered notice")
        assert len(sent) == 2
        recovered = sent[1][1]
        assert "recovered" in recovered
        assert "3 consecutive skipped tick(s)" in recovered
        assert "2 job(s) resumed" in recovered

        # Not re-armed on the next poll cycle.
        await asyncio.sleep(0.05)  # health: allow HX013 -- verifying no re-armed recovery notice on next poll
        assert len(sent) == 2
    finally:
        _cancel_watch_task(runner)


@pytest.mark.asyncio
async def test_recovery_is_not_sent_when_episode_reopens_inside_the_window(monkeypatch, tmp_path):
    monkeypatch.setattr(GHN, "_RECOVERY_WINDOW_SECONDS", 0.05)
    monkeypatch.setattr(GHN, "_POLL_SECONDS", 0.02)
    home = tmp_path / "home"
    home.mkdir()
    _write_state(home)
    sent = []
    runner = _runner(sent)
    _install_and_collect(monkeypatch, runner, tmp_path, home)
    try:
        await async_wait_until(lambda: len(sent) >= 1, what="boot-replay alert")
        assert len(sent) == 1

        # Close, then re-open inside the stability window.
        _write_state(
            home,
            consecutive_skip_ticks=0,
            alert_open=False,
            opened_at=None,
            skipped_job_ids=[],
            last_episode={"skip_ticks": 3, "job_ids": ["job-a", "job-b"], "recovered_at": "2026-01-01T00:10:00"},
            last_verdict="healthy",
            last_reason="ok",
        )
        await asyncio.sleep(0.03)  # health: allow HX013 -- poll schedules deferred recovery inside 0.05s window
        _write_state(home, consecutive_skip_ticks=3, alert_open=True, opened_at="2026-01-01T00:05:00")
        await asyncio.sleep(0.10)  # health: allow HX013 -- verifying flap cancelled recovery after window elapses
        # The flap cancelled the pending recovery; no recovered notice was posted.
        assert len(sent) == 1
    finally:
        _cancel_watch_task(runner)


@pytest.mark.asyncio
async def test_no_alert_when_no_episode_open(monkeypatch, tmp_path):
    monkeypatch.setattr(GHN, "_POLL_SECONDS", 0.02)
    home = tmp_path / "home"
    home.mkdir()
    _write_state(home, alert_open=False, consecutive_skip_ticks=0, last_verdict="healthy", last_reason="ok")
    sent = []
    runner = _runner(sent)
    _install_and_collect(monkeypatch, runner, tmp_path, home)
    try:
        await asyncio.sleep(0.05)  # health: allow HX013 -- verifying no alert is emitted across poll ticks
        assert sent == []
    finally:
        _cancel_watch_task(runner)


@pytest.mark.asyncio
async def test_served_secondary_profile_gets_its_own_alert(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    secondary = tmp_path / "secondary"
    secondary.mkdir()
    _write_state(secondary)
    _write_state(launch, consecutive_skip_ticks=1, alert_open=False)
    served_homes = {"bala": secondary}
    sent = []
    runner = _runner(sent, served_homes=served_homes)
    _patch_launch_home(monkeypatch, launch)

    loop = asyncio.get_running_loop()
    GHN.install_gateway_health_notices(runner, loop)
    try:
        await async_wait_until(lambda: len(sent) >= 1, what="secondary profile alert")
        # One alert, only for the secondary home (the launch home is not in alarm).
        assert len(sent) == 1
        assert "3 consecutive skipped tick(s)" in sent[0][1]
    finally:
        _cancel_watch_task(runner)
