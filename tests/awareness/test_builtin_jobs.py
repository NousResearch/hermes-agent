"""Behaviour contracts for built-in jobs: an MCP watcher waits for a server that is still
connecting instead of calling it broken, and a built-in run that succeeds resolves its open incident."""

from __future__ import annotations

import pytest

from awareness.posts import Post
from awareness import pull
from awareness.watchers import DEFINITIONS
from cron import builtin_jobs
from cron.incidents import get_incident, upsert_incident


def test_a_connecting_mcp_server_is_waited_for_not_called_broken(monkeypatch):
    states = iter(["connecting", "connecting", "connected"])
    current = {"status": "configured"}

    def status(server):
        return dict(current)

    def feed(server):
        return DEFINITIONS["gmail"] if current["status"] == "connected" else None

    def advance(seconds):
        current["status"] = next(states)

    monkeypatch.setattr(pull, "_mcp_status", status)
    monkeypatch.setattr(pull, "_mcp_feed_definition", feed)
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", lambda **kw: advance(0))
    monkeypatch.setattr(pull.time, "sleep", advance)
    assert pull._mcp_definition("mailfeed") is DEFINITIONS["gmail"]


def test_a_server_that_did_not_connect_is_a_failed_read_not_a_missing_feed(monkeypatch):
    monkeypatch.setattr(pull, "_mcp_status", lambda server: {"status": "failed", "error": "exit 1"})
    monkeypatch.setattr(pull, "_mcp_feed_definition", lambda server: None)
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", lambda **kw: [])
    with pytest.raises(pull.WatcherBroken) as raised:
        pull._mcp_definition("mailfeed")
    assert raised.value.failure.value == "failed" and "did not connect" in str(raised.value)


def test_a_successful_builtin_run_resolves_its_open_incident(monkeypatch):
    outcomes = iter([(False, "Watcher for gmail is broken: signed out"), (True, "")])
    monkeypatch.setitem(builtin_jobs._RUNNERS, "probe", f"{__name__}:_probe_runner")
    globals()["_probe_runner"] = lambda job, argument: next(outcomes)
    runner = builtin_jobs.builtin_runner("hermes-builtin:probe:x")
    job = {"id": "abc123def456"}
    ok, error = runner(job)
    incident_id, _ = upsert_incident(job["id"], error)
    assert not ok and get_incident(incident_id)["state"] == "detected"
    assert runner(job) == (True, "")
    assert get_incident(incident_id)["state"] == "resolved"


def _slow_tick(job, argument):
    from awareness.consent import WatchAccount

    pull.run_watch_tick(WatchAccount.parse(argument))
    return True, ""


@pytest.mark.parametrize("stop", ["timeout", "cancel"])
def test_a_builtin_run_stops_on_timeout_or_cancel_and_commits_nothing_after(monkeypatch, stop):
    import threading

    from awareness.queue import commit_tick, list_changes, read_cursor
    from tests.awareness.test_watcher_cursor import _gmail_feed

    read, details = _gmail_feed(40)
    reached, release, cancel = threading.Event(), threading.Event(), threading.Event()

    def hanging_read(request, **kwargs):
        if len(details) == 3:  # the 4th detail read hangs until the test lets it go
            reached.set()
            if stop == "cancel":
                cancel.set()
            # Like an agent turn, the hung step is told to stop through on_stop.
            with builtin_jobs.on_stop(release.set):
                assert release.wait(timeout=10)
        return read(request, **kwargs)

    monkeypatch.setattr(pull, "connector_read", hanging_read)
    monkeypatch.setitem(builtin_jobs._RUNNERS, "slow", f"{__name__}:_slow_tick")
    commit_tick("gmail", [], "0")
    ok, output = builtin_jobs.builtin_runner("hermes-builtin:slow:gmail")(
        {"id": "slow00000000"}, cancel, 2.0 if stop == "timeout" else None)
    assert reached.is_set() and not ok
    assert ("timed out" in output) if stop == "timeout" else ("cancelled" in output)
    # The dispatcher returned only after the stopped run wound down: no overlapping fire can start.
    assert not any(t.name == "builtin-slow" and t.is_alive() for t in threading.enumerate())
    assert len(details) == 4  # the abandoned run stopped at its next read
    assert list_changes(None) == [] and read_cursor("gmail") == "0"  # and committed nothing


def test_changing_digest_at_reschedules_the_one_digest_job(monkeypatch):
    from awareness import pipeline
    from cron.jobs import list_jobs
    from hermes_cli.config import read_raw_config, save_config

    monkeypatch.setattr(pipeline, "run_awareness_tick", lambda **_: "")
    pipeline.ensure_pipeline_jobs()
    digest = [j for j in list_jobs(include_disabled=True) if j["name"] == "Awareness digest"]
    assert [j["schedule"]["expr"] for j in digest] == ["0 8 * * *"]

    cfg = read_raw_config()
    cfg["awareness"] = {"digest_at": "09:30"}
    save_config(cfg)
    pipeline.run_tick_job(pipeline._job(pipeline.TICK_RUNNER), "")
    pipeline.ensure_pipeline_jobs()  # watching another account later must not add a second digest

    moved = [j for j in list_jobs(include_disabled=True) if j["name"] == "Awareness digest"]
    assert [(j["id"], j["schedule"]["expr"]) for j in moved] == [(digest[0]["id"], "30 9 * * *")]
    assert "T09:30:00" in moved[0]["next_run_at"]


def test_a_home_channel_added_after_creation_receives_the_next_wake(monkeypatch):
    from awareness import pipeline
    from cron.builtin_jobs import builtin_runner
    from cron.jobs import get_job
    from cron.scheduler_delivery import _resolve_delivery_targets

    monkeypatch.delenv("TELEGRAM_HOME_CHANNEL", raising=False)
    pipeline.ensure_pipeline_jobs()
    tick = pipeline._job(pipeline.TICK_RUNNER)
    assert tick is not None and tick["deliver"] == "local"  # no Inbox client, no home channel yet

    monkeypatch.setattr(pipeline, "_ration_and_wake",
                        lambda store, session_id, now: Post("Dana needs your OK.", "Dana", "From Gmail"))
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)
    runner = builtin_runner(tick["script"])
    assert runner is not None
    # With nowhere else to go a wake lands in the Hermes chat, which must not pin later wakes there.
    assert runner(tick, None, None) == (True, "")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "4242")  # the user sets a home channel later
    assert runner(tick, None, None) == (True, "Dana needs your OK.")

    # The run's output goes where the scheduler resolves the dispatched record: the new home channel.
    assert [(t["platform"], str(t["chat_id"])) for t in _resolve_delivery_targets(tick)] == [("telegram", "4242")]
    assert get_job(tick["id"])["deliver"] == "telegram"
