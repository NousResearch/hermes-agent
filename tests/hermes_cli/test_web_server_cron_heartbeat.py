"""Regression for #164885: the dashboard's cron routes report the ticker heartbeat age only when a
built-in ticker is expected to write it. An external provider (Chronos) fires jobs without one, so a
heartbeat left over from an earlier ticker must not reach clients as a stopped scheduler."""

import os
import time
from pathlib import Path

import pytest
import hermes_cli.web_server_cron as _web_server_cron


@pytest.fixture()
def isolated_profiles(tmp_path, monkeypatch):
    """Give profile discovery an isolated default home with one named profile."""
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker_alpha"

    for home in (default_home, worker_home):
        (home / "cron").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"default": default_home, "worker_alpha": worker_home}


def _write_heartbeat(home: Path, age_s: float, writer_pid: int | None) -> None:
    """A ticker heartbeat stamped ``age_s`` ago; with no pid it names no live writer."""
    stamp = str(time.time() - age_s) + (f" {writer_pid}" if writer_pid is not None else "")
    (home / "cron" / "ticker_heartbeat").write_text(stamp, encoding="utf-8")


class _ExternalProvider:
    name = "chronos"


@pytest.mark.parametrize(
    ("served_profiles", "writer_pid", "expect_age"),
    [
        pytest.param(["worker_alpha"], None, False, id="external-provider-alone"),
        # A container restart hands the old ticker's pid to the provider's gateway.
        pytest.param(["worker_alpha"], os.getpid(), False, id="external-provider-with-reused-pid"),
        pytest.param(["default", "worker_alpha"], None, True, id="multiplex-uses-builtin"),
    ],
)
def test_heartbeat_age_is_reported_only_when_a_builtin_ticker_should_write_it(
    isolated_profiles, monkeypatch, served_profiles, writer_pid, expect_age,
):
    home = isolated_profiles["worker_alpha"]
    with _web_server_cron._cron_store_scope(home) as cron_jobs:
        cron_jobs.create_job(prompt="say hello", schedule="every 5m")
    _write_heartbeat(home, 2 * 86400, writer_pid)
    monkeypatch.setattr(
        _web_server_cron, "_cron_profile_dicts",
        lambda **_: [{"name": name} for name in served_profiles])
    monkeypatch.setattr(
        "cron.scheduler_provider.resolve_cron_scheduler", lambda: _ExternalProvider())

    jobs = _web_server_cron._call_cron_for_profile("worker_alpha", "list_jobs")

    age = jobs[0]["scheduler_heartbeat_age_s"]
    if expect_age:
        assert age is not None and age > 86400
    else:
        assert age is None
