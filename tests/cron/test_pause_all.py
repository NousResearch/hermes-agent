"""``pause all`` / ``resume all``: resume brings back only what pause-all paused."""
from argparse import Namespace
from types import SimpleNamespace

import pytest

from cron import jobs
from cron.pause_all import PAUSE_ALL_REASON
from cron.pause_state import HELD_BY_PAUSE_ALL


def _states(home):
    with jobs.use_cron_store(home):
        return {job["name"]: (job["enabled"], job.get("paused_reason")) for job in jobs.load_jobs()}


@pytest.fixture()
def three_jobs(tmp_path):
    """Two active jobs and one the user paused by itself."""
    with jobs.use_cron_store(tmp_path):
        for name in ("digest", "backup", "mine"):
            jobs.create_job("ping", "every 1h", name=name)
        jobs.pause_job("mine", reason="paused from /cron")
    return tmp_path


def test_resume_all_leaves_the_users_own_pause_paused(three_jobs):
    from hermes_cli.cli_cron_lines import cron_command_lines

    with jobs.use_cron_store(three_jobs):
        paused = cron_command_lines("pause all")
    assert "2" in paused[0] and "/cron resume --all" in paused[0], paused
    assert _states(three_jobs) == {"digest": (False, PAUSE_ALL_REASON), "backup": (False, PAUSE_ALL_REASON),
                                   "mine": (False, "paused from /cron")}

    with jobs.use_cron_store(three_jobs):
        resumed = cron_command_lines("resume all")
    assert "2" in resumed[0] and "1 other job stays paused" in resumed[1], resumed
    assert _states(three_jobs) == {"digest": (True, None), "backup": (True, None),
                                   "mine": (False, "paused from /cron")}

    with jobs.use_cron_store(three_jobs):  # nothing left for resume all: the user's pause is still reported
        again = cron_command_lines("resume --all")
    assert "No jobs were paused" in again[0] and "stays paused" in again[1], again


def test_pause_all_reaches_a_recurring_job_stuck_in_error(tmp_path):
    """A recurring job in ``state=error`` still fires once its next run computes again, so it is paused."""
    from cron.pause_all import pause_all

    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job("ping", "every 1h", name="stuck")
        jobs.update_job(job["id"], {"state": "error"})
        assert [j["id"] for j in pause_all().paused] == [job["id"]]
        assert not jobs.is_job_runnable(jobs.get_job(job["id"]))


def test_resume_all_names_a_job_it_could_not_resume(tmp_path):
    from hermes_cli.cli_cron_lines import cron_command_lines

    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job("ping", "every 1h", name="soon")
        cron_command_lines("pause all")
        jobs.update_job(job["id"], {"schedule": {"kind": "once", "run_at": "2020-01-01T00:00:00+00:00"}})
        lines = cron_command_lines("resume all")
    assert lines[0] == "(x_x) No jobs were resumed.", lines
    assert lines[1].strip().startswith("(x_x) Still paused: soon"), lines


def test_hermes_cron_pause_all_then_resume_all(three_jobs, capsys):
    from hermes_cli.cron import cron_command

    with jobs.use_cron_store(three_jobs):
        assert cron_command(Namespace(cron_command="pause", job_id=None, all_jobs=True)) == 0
        out = capsys.readouterr().out
        assert "Paused 2 jobs." in out and "hermes cron resume --all" in out, out
        assert cron_command(Namespace(cron_command="resume", job_id=None, all_jobs=True,
                                      run_at=None, run_now=False)) == 0
        out = capsys.readouterr().out
    assert "Resumed 2 jobs; 1 other job stays paused." in out, out
    assert _states(three_jobs)["mine"] == (False, "paused from /cron")


def test_a_viewer_may_send_pause_all_and_resume_all_but_no_one_job_write():
    from gateway.session_commands import AuthorityRefusal, _refuse_unsupported

    viewer, ref = SimpleNamespace(subscriptions={"s"}), SimpleNamespace(session_id="s")
    for arg in ("pause all", "resume all", "pause --all"):
        _refuse_unsupported(viewer, ref, "control", "cron", arg, None)
    for arg in ("pause abc123", "resume abc123", "run abc123", "pause ALL", "resume --ALL"):
        with pytest.raises(AuthorityRefusal):
            _refuse_unsupported(viewer, ref, "control", "cron", arg, None)


def test_a_bulk_change_is_one_save_that_lands_whole_or_not_at_all(three_jobs, monkeypatch):
    from cron import scheduler
    from cron.pause_all import pause_all, resume_all

    saves, notified, real_save = [], [], jobs.save_jobs
    disk_full = {"now": True}

    def save(*args, **kwargs):
        saves.append(1)
        if disk_full["now"]:
            raise OSError("disk full")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(jobs, "save_jobs", save)
    monkeypatch.setattr(scheduler, "_notify_provider_jobs_changed", lambda: notified.append(1))
    with jobs.use_cron_store(three_jobs):
        for change, done in ((pause_all, "paused"), (resume_all, "resumed")):
            before = jobs.load_jobs()
            disk_full["now"] = True
            with pytest.raises(OSError):
                change()
            assert jobs.load_jobs() == before and not notified
            disk_full["now"] = False
            saves.clear()
            assert [j["name"] for j in getattr(change(), done)] == ["digest", "backup"]
            assert (len(saves), len(notified)) == (1, 1)
            notified.clear()


def test_permanent_block_survives_bulk_resume(three_jobs):
    from cron.pause_all import pause_all, resume_all
    from cron.scheduler_prompt import _block_and_pause_job

    with jobs.use_cron_store(three_jobs):
        pause_all()
        for name in ("digest", "mine"):
            _block_and_pause_job(jobs.resolve_job_ref(name)["id"], name, "blocked config")
        assert [job["name"] for job in resume_all().resumed] == ["backup"]
    assert _states(three_jobs)["digest"] == (False, "Auto-paused by scheduler: blocked config")
    assert _states(three_jobs)["mine"] == (False, "paused from /cron")


def test_a_fire_in_flight_during_pause_all_cannot_lift_it(tmp_path, monkeypatch):
    """A fire whose admission went unknown after pause all must not restamp the pause: its receipt
    lifts only the pause it recorded, so a restamp let the run resume the job pause all stopped.
    Until that receipt proves the run terminal, resume all must not re-arm a job that may have run."""
    import json

    from cron.pause_all import pause_all, resume_all
    from cron.scheduler_authority import _lift_pause, journal_path, pause_for_unknown

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    unknown = "Canonical cron unknown; no automatic re-execution"
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job("ping", "every 1h", name="digest")
        journal = journal_path(job["id"], "exec-1")
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({"params": {}, "receipt": None}), encoding="utf-8")
        pause_all()
        pause_for_unknown(job["id"], "exec-1", unknown)
        assert not resume_all().resumed
        assert _states(tmp_path) == {"digest": (False, unknown)}
        _lift_pause(job["id"], json.loads(journal.read_text(encoding="utf-8")).get("pause_recorded"))
        assert _states(tmp_path) == {"digest": (False, PAUSE_ALL_REASON)}
        assert [j["name"] for j in resume_all().resumed] == ["digest"]


def test_pause_all_after_an_unknown_run_holds_the_job_once_it_settles(three_jobs, monkeypatch, capsys):
    """Unknown first, then pause all: resume all skips the job while the run is unknown, and once it
    settles the job stays paused under pause all, unless the user resumed it meanwhile. The user's
    own pause is left byte-identical. Both bulk commands say which jobs wait for confirmation."""
    import json

    from cron.pause_all import resume_all
    from cron.scheduler_authority import _lift_pause, journal_path, pause_for_unknown
    from hermes_cli.cli_cron_lines import cron_command_lines
    from hermes_cli.cron import cron_command

    monkeypatch.setenv("HERMES_HOME", str(three_jobs))
    unknown = "Canonical cron unknown; no automatic re-execution"
    held_line = "2 jobs stay paused until their last run is confirmed; run /cron resume --all again after that."
    with jobs.use_cron_store(three_jobs):
        ids = {name: jobs.resolve_job_ref(name)["id"] for name in ("digest", "backup", "mine")}
        mine_before = jobs.get_job(ids["mine"])
        journals = {}
        for name in ("digest", "backup"):
            journals[name] = journal_path(ids[name], f"exec-{name}")
            journals[name].parent.mkdir(parents=True, exist_ok=True)
            journals[name].write_text(json.dumps({"params": {"job_id": ids[name]}, "receipt": None}),
                                      encoding="utf-8")
            pause_for_unknown(ids[name], f"exec-{name}", unknown)
        assert cron_command_lines("pause all") == [held_line]  # never "No active jobs to pause"
        assert jobs.get_job(ids["mine"]) == mine_before
        assert cron_command_lines("resume all") == [
            "(x_x) No jobs were resumed.", f"  {held_line}", "  1 other job stays paused."]
        assert cron_command(Namespace(cron_command="pause", job_id=None, all_jobs=True)) == 0
        assert cron_command(Namespace(cron_command="resume", job_id=None, all_jobs=True,
                                      run_at=None, run_now=False)) == 0
        out = capsys.readouterr().out
        assert "No active jobs" not in out and out.count("hermes cron resume --all' again") == 2, out
        jobs.resume_job(ids["backup"])  # the user resumes one job while its run is still unknown
        assert HELD_BY_PAUSE_ALL not in jobs.get_job(ids["backup"])
        for name in ("digest", "backup"):
            _lift_pause(ids[name], json.loads(journals[name].read_text(encoding="utf-8"))["pause_recorded"])
        assert _states(three_jobs) == {"digest": (False, PAUSE_ALL_REASON), "backup": (True, None),
                                       "mine": (False, "paused from /cron")}
        assert HELD_BY_PAUSE_ALL not in jobs.get_job(ids["digest"])
        assert [j["name"] for j in resume_all().resumed] == ["digest"]


def test_one_job_pause_and_resume_keep_extra_tokens(three_jobs):
    """Only a bulk target is strict; ``/cron pause <id> <extra>`` keeps main's first-positional parse."""
    from hermes_cli.cli_cron_lines import cron_command_lines

    with jobs.use_cron_store(three_jobs):
        cron_command_lines("pause digest brief")
        assert _states(three_jobs)["digest"] == (False, "paused from /cron")
        cron_command_lines("resume digest --name x")
    assert _states(three_jobs)["digest"] == (True, None)


def test_a_job_named_all_is_paused_by_name(tmp_path):
    from hermes_cli.cli_cron_lines import cron_command_lines

    with jobs.use_cron_store(tmp_path):
        jobs.create_job("ping", "every 1h", name="all")
        jobs.create_job("ping", "every 1h", name="other")
        for command in ("pause other --all", "pause --all other", "pause all other"):
            cron_command_lines(command)
            assert all(j["enabled"] for j in jobs.load_jobs())
        from gateway.session_cron_commands import _viewer_bulk_lines
        from persistence.core.errors import AuthorityRefusal

        with pytest.raises(AuthorityRefusal):
            _viewer_bulk_lines("pause all")
        undo = _viewer_bulk_lines("pause --all")[0].split("/cron ")[-1]
        assert undo == "resume --all"
        _viewer_bulk_lines(undo)
        assert all(j["enabled"] for j in jobs.load_jobs())
        cron_command_lines("pause all")
    assert _states(tmp_path) == {"all": (False, "paused from /cron"), "other": (True, None)}
