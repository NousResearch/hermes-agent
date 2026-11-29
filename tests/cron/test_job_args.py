"""Shared script admission for cron storage and tool arguments (issue #105761).

Regression coverage: the validator used to accept a script path that pointed
at a file that doesn't exist, only failing later at every cron fire with a
generic "Script not found" error from cron/scheduler_script.py. It also
hardcoded "~/.hermes/scripts/" in its messages even though resolution goes
through get_hermes_home(), which is per-profile.
"""

from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from cron.jobs_invariants import _validate_cron_script_path
from cron import jobs


@pytest.fixture
def script_store(tmp_path, monkeypatch):
    """Real store APIs, confined to the test's synthetic profile."""
    home = get_hermes_home()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(jobs, "CRON_DIR", home / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", home / "cron" / "output")
    return home


def _deny_script_read(monkeypatch, target):
    original = Path.open

    def open_path(path, *args, **kwargs):
        if path.resolve() == target.resolve():
            raise PermissionError("synthetic script read denial")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)


class TestNoAgentScriptAdmission:
    @pytest.mark.parametrize("paused", [False, True], ids=["active", "paused"])
    @pytest.mark.parametrize("case", ["present", "missing", "unreadable", "foreign", "misplaced"])
    def test_creation_checks_readiness_without_forbidding_inert_setup(
        self, script_store, monkeypatch, paused, case,
    ):
        home = script_store
        target = home / "scripts" / "fixture.sh"
        if case == "foreign":
            target = home.parent / "foreign-profile" / "scripts" / "fixture.sh"
            target.parent.mkdir(parents=True)
        elif case in {"present", "unreadable"}:
            target.parent.mkdir(exist_ok=True)
        if case == "misplaced":
            misplaced = Path.home() / ".hermes" / "scripts" / "fixture.sh"
            misplaced.parent.mkdir(parents=True)
            misplaced.write_text("echo other profile fixture\n", encoding="utf-8")
        if case not in {"missing", "misplaced"}:
            target.write_text("#!/bin/sh\necho fixture\n", encoding="utf-8")
        if case == "unreadable":
            _deny_script_read(monkeypatch, target)
        script = str(target) if case == "foreign" else "fixture.sh"
        rejected = case == "foreign" or (not paused and case in {"missing", "unreadable", "misplaced"})
        args = dict(prompt=None, schedule="every 1h", repeat=1, script=script,
                    no_agent=True, deliver="local", paused=paused)

        if rejected:
            with pytest.raises(ValueError):
                jobs.create_job(**args)
            assert jobs.load_jobs() == []
        else:
            job = jobs.create_job(**args)
            stored = jobs.get_job(job["id"])
            assert stored["enabled"] is (not paused)
            assert (stored["next_run_at"] is None) is paused
            assert stored["repeat"] == {"times": 1, "completed": 0}
            assert stored.get("last_run_at") is None
        if case in {"missing", "misplaced"}:
            assert not (home / "scripts").exists()

    @pytest.mark.parametrize("entry", ["resume", "enable", "reschedule", "refill", "rearm_oneshot", "force_claim"])
    @pytest.mark.parametrize("case", ["missing", "unreadable", "foreign", "misplaced"])
    def test_arming_rechecks_the_stored_script_without_spending_a_run(
        self, script_store, monkeypatch, entry, case,
    ):
        home = script_store
        target = home / "scripts" / "fixture.sh"
        target.parent.mkdir(exist_ok=True)
        target.write_text("#!/bin/sh\necho fixture\n", encoding="utf-8")
        schedule = "2099-01-01T00:00:00+00:00" if entry == "rearm_oneshot" else "every 1h"
        job = jobs.create_job(prompt=None, schedule=schedule, repeat=1,
                              script="fixture.sh", no_agent=True, paused=True)
        assert jobs.get_job(job["id"])["next_run_at"] is None
        if entry == "rearm_oneshot":
            records = jobs.load_jobs()
            records[0].update(state="completed", enabled=False,
                              repeat={"times": 1, "completed": 1}, next_run_at=None)
            jobs.save_jobs(records)
        if entry in {"reschedule", "refill"}:
            jobs.resume_job(job["id"])
        if entry == "refill":
            records = jobs.load_jobs()
            records[0]["next_run_at"] = None
            jobs.save_jobs(records)

        original_open = Path.open
        if case == "missing":
            target.unlink()
        elif case == "unreadable":
            _deny_script_read(monkeypatch, target)
        elif case == "misplaced":
            target.unlink()
            misplaced = Path.home() / ".hermes" / "scripts" / "fixture.sh"
            misplaced.parent.mkdir(parents=True)
            misplaced.write_text("echo other profile fixture\n", encoding="utf-8")
        else:
            foreign = home.parent / "foreign-profile" / "scripts" / "fixture.sh"
            foreign.parent.mkdir(parents=True)
            foreign.write_text("echo foreign fixture\n", encoding="utf-8")
            # Seed a legacy record through the real store, not through the
            # admission API under test. No ticker or execution is started.
            records = jobs.load_jobs()
            records[0]["script"] = str(foreign)
            jobs.save_jobs(records)
        before = jobs.get_job(job["id"])
        assert before is not None
        raw_before = jobs.JOBS_FILE.read_bytes()
        expected_repeat = {"times": 1, "completed": 1 if entry == "rearm_oneshot" else 0}
        assert before["repeat"] == expected_repeat

        attempts = {
            "resume": lambda: jobs.resume_job(job["id"]),
            "enable": lambda: jobs.update_job(job["id"], {"enabled": True, "state": "scheduled"}),
            "reschedule": lambda: jobs.update_job(job["id"], {"next_run_at": "2099-01-01T00:00:00+00:00"}),
            "refill": lambda: jobs.update_job(job["id"], {"name": "fixture metadata edit"}),
            "rearm_oneshot": lambda: jobs.rearm_oneshot(job["id"], "2099-01-02T00:00:00+00:00"),
            "force_claim": lambda: jobs.claim_job_for_fire(job["id"], force=True),
        }

        with pytest.raises(ValueError):
            attempts[entry]()

        stored_after = jobs.get_job(job["id"])
        assert stored_after is not None
        assert stored_after == before
        assert jobs.JOBS_FILE.read_bytes() == raw_before
        assert stored_after["repeat"] == expected_repeat
        monkeypatch.setattr(Path, "open", original_open)

        # A completed one-shot stays terminal until explicit rearm; other
        # broken legacy records can be paused before repairing their script.
        if entry != "rearm_oneshot":
            paused = jobs.pause_job(job["id"])
            assert paused is not None
            assert paused["enabled"] is False
        target.write_text("#!/bin/sh\necho repaired fixture\n", encoding="utf-8")
        jobs.update_job(job["id"], {"script": "fixture.sh"})
        if entry in {"reschedule", "refill"}:
            jobs.resume_job(job["id"])
        if entry == "refill":
            records = jobs.load_jobs()
            records[0]["next_run_at"] = None
            jobs.save_jobs(records)
        healthy = attempts[entry]()
        if entry == "force_claim":
            assert healthy is True
            healthy = jobs.get_job(job["id"])
        assert healthy is not None
        assert healthy["enabled"] is True
        assert healthy["next_run_at"] is not None
        assert healthy["repeat"] == {"times": 1, "completed": 0}
        assert healthy.get("last_run_at") is None


class TestValidateCronScriptPath:
    def test_missing_script_file_is_rejected_at_creation_time(self):
        error = _validate_cron_script_path("does_not_exist.sh")
        assert error is not None
        assert "not found" in error.lower()

    @pytest.mark.parametrize("unreadable", [False, True], ids=["readable", "unreadable"])
    def test_existing_script_file_passes(self, monkeypatch, unreadable):
        scripts_dir = get_hermes_home() / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        (scripts_dir / "real.sh").write_text("#!/bin/sh\necho hi\n")
        if unreadable:
            _deny_script_read(monkeypatch, scripts_dir / "real.sh")
        # The argument validator retains its existing file-only contract;
        # the storage admission check owns no-agent activation readiness.
        assert _validate_cron_script_path("real.sh") is None

    def test_missing_file_error_names_the_resolved_scripts_dir(self):
        # The resolved dir must appear literally so the message stays correct
        # under profiles, where get_hermes_home() is not the global ~/.hermes.
        scripts_dir = get_hermes_home() / "scripts"
        error = _validate_cron_script_path("missing.py")
        assert str(scripts_dir) in error

    def test_absolute_path_error_names_the_resolved_scripts_dir_not_global_literal(self):
        scripts_dir = get_hermes_home() / "scripts"
        error = _validate_cron_script_path("/etc/passwd")
        assert str(scripts_dir) in error
