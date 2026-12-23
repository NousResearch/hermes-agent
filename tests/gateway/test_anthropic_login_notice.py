"""The gateway warns a profile's home channels when its Anthropic OAuth login is getting old (#146091).

Anthropic does not publish when a subscription login's refresh grant ends, so the notice reports the
recorded age and a remedy — never a predicted deadline — once ``auth.oauth_warn_after_days`` is met,
once a day per login and channel.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from gateway.anthropic_login_notice import send_anthropic_login_notices
from gateway.config import Platform


def _days_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def _write_login(home, *, days_ago: float | None) -> None:
    row = {
        "id": "a1b2c3", "label": "anthropic-oauth-1", "auth_type": "oauth", "source": "manual:hermes_pkce",
        "priority": 0, "access_token": "sk-ant-oat01-test", "refresh_token": "rt-test",
        "base_url": "https://api.anthropic.com",
    }
    if days_ago is not None:
        row["login_obtained_at"] = _days_ago(days_ago)
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"anthropic": [row]}}), encoding="utf-8")


class _Runner:
    """Just the surface the notice reads: served homes and the home-channel send."""

    def __init__(self, home) -> None:
        self._served_profile_homes = {"default": home}
        self._primary_profile_name = "default"
        self.sent: list[str] = []
        self._home = SimpleNamespace(chat_id="999", thread_id=None)

    def _served_home_channel_transports(self):
        yield None, Platform.TELEGRAM, SimpleNamespace(), self._home, object()

    async def _send_home_channel_message(self, platform, home, transport, message, failure_fmt) -> bool:
        self.sent.append(message)
        return True


def test_an_old_login_warns_once_a_day_and_a_young_one_stays_silent(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _Runner(tmp_path)

    _write_login(tmp_path, days_ago=5)
    asyncio.run(send_anthropic_login_notices(runner))
    assert runner.sent == [], "a freshly recorded login has nothing to warn about"

    _write_login(tmp_path, days_ago=22)
    asyncio.run(send_anthropic_login_notices(runner))
    asyncio.run(send_anthropic_login_notices(runner))  # the hourly re-check, or a restart, the same day
    assert len(runner.sent) == 1
    message = runner.sent[0]
    assert "22 days old" in message
    assert "hermes auth add anthropic --type oauth" in message
    assert "Refresh token expired" in message
    marker = json.loads((tmp_path / "anthropic_login_notice.json").read_text(encoding="utf-8"))
    assert list(marker["by_login"].values()) == [["telegram:999:"]]


def test_a_login_without_a_recorded_time_is_never_warned(tmp_path, monkeypatch) -> None:
    """A pre-tracking login has no age to report; guessing one could announce the wrong deadline."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _Runner(tmp_path)
    _write_login(tmp_path, days_ago=None)

    asyncio.run(send_anthropic_login_notices(runner))

    assert runner.sent == []
    assert not (tmp_path / "anthropic_login_notice.json").exists()


def test_switching_back_to_an_already_warned_login_does_not_repeat_the_notice(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _Runner(tmp_path)
    _write_login(tmp_path, days_ago=30)
    first = (tmp_path / "auth.json").read_bytes()
    asyncio.run(send_anthropic_login_notices(runner))
    _write_login(tmp_path, days_ago=22)
    asyncio.run(send_anthropic_login_notices(runner))
    (tmp_path / "auth.json").write_bytes(first)
    asyncio.run(send_anthropic_login_notices(runner))

    assert len(runner.sent) == 2
    assert "30 days old" in runner.sent[0]
    assert "22 days old" in runner.sent[1]


@pytest.mark.parametrize(("warn_after", "expect_warning"), [(21, True), (30, False)])
def test_the_configured_threshold_decides_the_warning(tmp_path, monkeypatch, warn_after, expect_warning) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"auth:\n  oauth_warn_after_days: {warn_after}\n", encoding="utf-8")
    runner = _Runner(tmp_path)
    _write_login(tmp_path, days_ago=22)

    asyncio.run(send_anthropic_login_notices(runner))

    assert (len(runner.sent) == 1) is expect_warning


def test_profile_without_its_own_login_does_not_repeat_the_root_warning(tmp_path, monkeypatch):
    import hermes_constants

    child = tmp_path / "profiles" / "other"
    child.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(child))
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    _write_login(tmp_path, days_ago=22)
    runner = _Runner(child)

    asyncio.run(send_anthropic_login_notices(runner))

    assert runner.sent == []
    assert not (child / "anthropic_login_notice.json").exists()
    assert not (child / "auth.json").exists()


def test_a_config_outage_skips_the_profile_instead_of_stopping_housekeeping(tmp_path, monkeypatch):
    from hermes_cli import config_effective
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable(*args, **kwargs):
        raise ConfigBackendUnavailable("offline")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_login(tmp_path, days_ago=22)
    runner = _Runner(tmp_path)
    monkeypatch.setattr(config_effective, "load_user_config_effective", unavailable)

    asyncio.run(send_anthropic_login_notices(runner))

    assert runner.sent == []
    assert not (tmp_path / "anthropic_login_notice.json").exists()
