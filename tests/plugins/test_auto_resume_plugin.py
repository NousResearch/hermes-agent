"""Tests for the bundled auto-resume plugin, driven through plugin discovery, its slash command, the
``on_session_end`` hook and the real cron store."""

import json
import time
from datetime import datetime, timedelta

import pytest

SESSION = "20260101_120000_abc123"


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    """The enabled plugin as Hermes loads it: ``command(args)`` and ``turn_ended(**fields)``."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("plugins:\n  enabled: [auto-resume]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    import tools.schemas  # registers cronjob_manage
    from hermes_cli.plugins import PluginManager

    manager = PluginManager()
    manager.discover_and_load()

    class Driver:
        hermes_home = home
        workdir = tmp_path

        def command(self, args="", session_id=SESSION, platform="cli", **context):
            handler = manager._plugin_commands["autoresume"]["handler"]
            return handler(args, session_id=session_id, platform=platform, **context)

        def turn_ended(self, session_id=SESSION, **fields):
            manager.invoke_hook("on_session_end", session_id=session_id, platform="cli", **{
                "completed": False, "interrupted": False, "failure_class": None,
                "failure_resets_at": None, **fields})

        def request_failed(self, provider, session_id=SESSION):
            manager.invoke_hook("api_request_error", session_id=session_id, provider=provider)

        def limit_hit(self, resets_at=None, **fields):
            self.turn_ended(failure_class="rate_limit", failure_resets_at=resets_at, **fields)

    return Driver()


def jobs():
    from cron.jobs import list_jobs
    return [job for job in list_jobs(include_disabled=True) if job["name"].startswith("auto-resume-")]


def run_time(job):
    return datetime.fromisoformat(job["next_run_at"]).timestamp()


def test_limit_schedules_one_shot_job_ten_seconds_after_reset(plugin):
    assert plugin.command("on") == (
        "Auto-resume is ON. If a usage limit is hit, I will schedule a one-time task to resume when it resets.")
    reset = time.time() + 3600
    plugin.limit_hit(resets_at=reset)

    [job] = jobs()
    assert job["name"] == f"auto-resume-{SESSION}"
    assert run_time(job) == pytest.approx(reset + 10, abs=2)
    assert job["repeat"]["times"] == 1
    assert job["workdir"] == str(plugin.workdir)


def test_off_cancels_the_pending_job_and_stops_scheduling(plugin):
    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600)
    assert plugin.command("off") == "Auto-resume is OFF."
    assert jobs() == []
    plugin.limit_hit(resets_at=time.time() + 3600)
    assert jobs() == []


def test_status_shows_toggle_and_scheduled_time(plugin):
    assert plugin.command() == "Auto-resume is OFF."
    plugin.command("on")
    assert plugin.command() == "Auto-resume is ON. No resume is scheduled."
    plugin.limit_hit(resets_at=datetime(2099, 5, 4, 12, 30).timestamp())
    assert plugin.command() == "Auto-resume is ON. Resume scheduled for 2099-05-04 12:30."


def test_same_limit_never_schedules_twice(plugin):
    plugin.command("on")
    reset = time.time() + 3600
    plugin.limit_hit(resets_at=reset)
    plugin.limit_hit(resets_at=reset + 60)
    [job] = jobs()
    assert run_time(job) == pytest.approx(reset + 10, abs=2)


@pytest.mark.parametrize("fields", [
    {"failure_class": "auth"},
    {"interrupted": True},
])
def test_other_failures_schedule_nothing(plugin, fields):
    plugin.command("on")
    plugin.turn_ended(**fields)
    assert jobs() == []


# Hermes calls a plan limit without a reset time "billing", and a routed provider's 429 "upstream_rate_limit".
@pytest.mark.parametrize("failure_class", ["rate_limit", "billing", "upstream_rate_limit"])
def test_every_class_a_usage_limit_arrives_as_is_resumed(plugin, failure_class):
    plugin.command("on")
    plugin.turn_ended(failure_class=failure_class)
    assert len(jobs()) == 1


def test_state_file_with_only_the_basic_keys_works(plugin):
    (plugin.hermes_home / "auto-resume-state.json").write_text(json.dumps(
        {"enabled": True, "session_id": SESSION, "workdir": str(plugin.workdir)}), encoding="utf-8")
    plugin.limit_hit()
    [job] = jobs()
    assert job["deliver"] == "local"


def test_only_the_saved_session_is_resumed(plugin):
    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600, session_id="another-session")
    assert jobs() == []


def test_turning_on_elsewhere_moves_the_resume_to_that_session(plugin):
    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600)
    plugin.command("on", session_id="another-session")
    assert jobs() == []
    plugin.limit_hit(resets_at=time.time() + 3600, session_id="another-session")
    assert [job["name"] for job in jobs()] == ["auto-resume-another-session"]


def test_turned_on_before_the_first_message_binds_the_session_that_follows(plugin, monkeypatch):
    plugin.command("on", session_id="", session_key="agent:main:telegram:dm:42")
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:telegram:dm:99")
    plugin.limit_hit(resets_at=time.time() + 3600, session_id="stranger")
    assert jobs() == []
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:telegram:dm:42")
    plugin.limit_hit(resets_at=time.time() + 3600)
    assert [job["name"] for job in jobs()] == [f"auto-resume-{SESSION}"]


def test_finishing_a_turn_first_cancels_the_pending_resume(plugin):
    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600)
    plugin.turn_ended(completed=True)
    assert jobs() == []


def fire_pending_job():
    """What the ticker leaves behind once the one-shot ran: a finished record with no next run."""
    from cron.jobs import mark_job_run
    [job] = [job for job in jobs() if job["next_run_at"]]
    mark_job_run(job["id"], True)


def test_unknown_reset_waits_five_minutes_and_rechecks_once(plugin):
    plugin.command("on")
    for _ in range(2):
        plugin.limit_hit()
        [job] = [job for job in jobs() if job["next_run_at"]]
        assert run_time(job) == pytest.approx(time.time() + 300, abs=5)
        fire_pending_job()
    plugin.limit_hit()
    assert not [job for job in jobs() if job["next_run_at"]]


def test_a_finished_turn_restores_the_recheck(plugin):
    plugin.command("on")
    for _ in range(2):
        plugin.limit_hit()
        fire_pending_job()
    plugin.turn_ended(completed=True)
    plugin.limit_hit()
    assert [job for job in jobs() if job["next_run_at"]]


def test_reset_already_past_counts_as_unknown(plugin):
    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() - 60)
    [job] = jobs()
    assert run_time(job) == pytest.approx(time.time() + 300, abs=5)


@pytest.mark.parametrize("windows, wait", [
    ([("account", 100, 3600), ("account", 40, 90000)], 3600),
    ([("account", 100, 3600), ("account", 100, 90000)], 90000),  # both must reopen
    ([("account", 100, 3600), ("model", 100, 90000)], 3600),  # that cap may be another model's
    ([("account", 60, 3600), ("model", 100, 90000)], 90000),
    ([("account", 60, 3600)], 300 - 10),  # nothing is used up: a short throttle, so guess
])
def test_reset_time_is_read_from_account_usage_when_the_error_has_none(plugin, monkeypatch, windows, wait):
    from agent import account_usage

    now = datetime.now().astimezone()
    snapshot = account_usage.AccountUsageSnapshot(
        provider="anthropic", source="test", fetched_at=now, windows=tuple(
            account_usage.AccountUsageWindow("w", used, now + timedelta(seconds=seconds), scope=scope)
            for scope, used, seconds in windows))
    monkeypatch.setattr(account_usage, "fetch_account_usage", lambda provider, *, read_only: (
        snapshot if provider == "anthropic" and read_only else None))
    plugin.command("on")
    plugin.request_failed("anthropic")
    plugin.limit_hit()
    [job] = jobs()
    assert run_time(job) == pytest.approx(now.timestamp() + wait + 10, abs=5)


RESET = datetime(2099, 1, 1, 12, 0).astimezone()


@pytest.mark.parametrize("text, wait", [
    ("{'type': 'usage_limit_reached', 'resets_in_seconds': 7200}", 7200),
    ('"retry-after": "7200"', 7200),
    ("provider quota exhausted (429); retry after 7200s.", 7200),
    (f"'resets_at': {int(RESET.timestamp())}", None),
    (f'"reset_at": "{RESET.isoformat()}"', None),
])
def test_reset_time_is_read_from_the_log_when_the_hook_has_none(plugin, text, wait):
    logged = datetime.now().replace(microsecond=0)
    stamp = f"{logged:%Y-%m-%d %H:%M:%S},000 WARNING"
    logs = plugin.hermes_home / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "agent.log").write_text(
        f"2020-01-01 00:00:00,000 WARNING [{SESSION}] agent: HTTP 429 resets_in_seconds: 111\n"
        f"{stamp} [{SESSION}] agent: HTTP 429 {text}\n"
        f"{stamp} [another-session] agent: HTTP 429 resets_in_seconds: 222\n", encoding="utf-8")
    plugin.command("on")
    plugin.limit_hit()
    [job] = jobs()
    expected = logged.timestamp() + wait if wait else RESET.timestamp()
    assert run_time(job) == pytest.approx(expected + 10, abs=2)


def test_messaging_session_answers_in_its_chat_and_local_session_stays_quiet(plugin):
    from types import SimpleNamespace

    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600)
    assert jobs()[0]["deliver"] == "local"
    plugin.command("on", session_id="tg", platform="telegram",
                   source=SimpleNamespace(chat_id="-100", thread_id="7"))
    plugin.limit_hit(resets_at=time.time() + 3600, session_id="tg")
    assert jobs()[0]["deliver"] == "telegram:-100:7"


@pytest.fixture
def run_script(plugin, monkeypatch):
    """Runs the job's script as cron would, ``after`` seconds from now; returns (exit code, argv or None)."""
    import runpy
    import subprocess

    def run(after):
        calls = []
        now = time.time()
        with monkeypatch.context() as patch:
            patch.setattr(time, "time", lambda: now + after)
            patch.setattr(subprocess, "run",
                          lambda argv, **_: calls.append(argv) or subprocess.CompletedProcess(argv, 3))
            code = runpy.run_path(str(plugin.hermes_home / "scripts" / "auto_resume_session.py"))["main"]()
        return code, calls[0] if calls else None
    return run


def test_job_script_resumes_the_saved_session(plugin, run_script):
    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600)
    code, argv = run_script(after=3700)
    assert code == 3  # a failed resume is a failed cron run
    assert argv[-6:] == ["chat", "--resume", SESSION, "--quiet", "--query",
                         "Usage limit has reset. Continue seamlessly from where you left off."]


@pytest.mark.parametrize("change", [
    lambda plugin: plugin.command("off"),
    lambda plugin: plugin.command("on", session_id="another-session"),
    lambda plugin: plugin.turn_ended(completed=True),
    lambda plugin: plugin.limit_hit(resets_at=time.time() + 9000),  # a newer limit has its own job
], ids=["off", "moved", "continued", "newer-limit"])
def test_overdue_job_does_nothing_once_its_resume_is_obsolete(plugin, run_script, change):
    """The reset passed but cron has not fired yet (gateway down, or between two ticks)."""
    from cron.jobs import update_job

    plugin.command("on")
    plugin.limit_hit(resets_at=time.time() + 3600)
    past = datetime.fromtimestamp(time.time() - 30).astimezone().isoformat()
    update_job(jobs()[0]["id"], {"next_run_at": past})
    change(plugin)
    assert run_script(after=3700) == (0, None)


def test_job_runs_in_the_folder_of_the_turn_that_hit_the_limit(plugin):
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd

    plugin.command("on")
    project = plugin.workdir / "project"
    project.mkdir()
    token = set_session_cwd(str(project))
    try:
        plugin.limit_hit(resets_at=time.time() + 3600)
    finally:
        reset_session_cwd(token)
    assert jobs()[0]["workdir"] == str(project)
