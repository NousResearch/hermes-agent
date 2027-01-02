"""Tests for the cron degenerate-output guards (qwen4 cron incident, Dec 2026).

G2: continuity injection skips repetition-dominated archives.
G3: the completion path books repetition-dominated answers FAILED, never COMPLETED.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def _garbage_answer() -> str:
    """The qwen4 incident shape: one repeated line dominating a long reply."""
    line = "ALERT: " + "abcdefghij" * 15
    return "\n".join(line for _ in range(30))


def _normal_answer() -> str:
    return (
        "Heartbeat status: all checks green. The gateway restarted cleanly at 02:49 and the "
        "provider on :8050 is healthy. No state transitions since the last report. "
        "Disk usage is at 61% and backups completed this morning. Nothing to escalate."
    )


def _framed_archive(answer: str) -> str:
    """Legacy-shaped archive whose answer comes from a ``## Response`` section."""
    return "# Cron Job: hb\n\n## Prompt\nHeartbeat.\n\n## Response\n" + answer + "\n"


class TestDegenerateContinuityGuard:
    """G2 — _is_degenerate_continuity rejects repetition-dominated archives."""

    def test_garbage_is_flagged(self):
        from cron.scheduler_prompt import _is_degenerate_continuity

        assert _is_degenerate_continuity(_garbage_answer()) is True

    def test_normal_report_passes(self):
        from cron.scheduler_prompt import _is_degenerate_continuity

        assert _is_degenerate_continuity(_normal_answer()) is False

    def test_short_answer_passes(self):
        from cron.scheduler_prompt import _is_degenerate_continuity

        assert _is_degenerate_continuity("ok") is False
        assert _is_degenerate_continuity("") is False
        assert _is_degenerate_continuity(None) is False


class TestContinuityInjectionSkip:
    """G2 — injection skips a degenerate latest archive and falls back to an older one."""

    @pytest.fixture
    def cron_env(self, tmp_path, monkeypatch):
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "cron").mkdir()
        (hermes_home / "cron" / "output").mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        import cron.jobs as jobs_mod
        monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
        monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
        monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
        monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")
        return hermes_home

    def test_skips_degenerate_latest_archive(self, cron_env):
        from cron.jobs import create_job, OUTPUT_DIR
        from cron.scheduler_prompt import _inject_context_from

        job_a = create_job(prompt="Upstream", schedule="every 1h")
        job = create_job(prompt="Heartbeat", schedule="every 10m", context_from=job_a["id"])
        out_dir = OUTPUT_DIR / job_a["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        older = out_dir / "2026-12-07_01-00-00.md"
        newer = out_dir / "2026-12-07_02-00-00.md"
        older.write_text(_framed_archive(_normal_answer()), encoding="utf-8")
        newer.write_text(_framed_archive(_garbage_answer()), encoding="utf-8")

        prompt, injected = _inject_context_from(job, "Report now.")

        assert injected is True
        assert "ALERT: abcdefghij" not in prompt
        assert "Heartbeat status: all checks green." in prompt

    def test_no_usable_archive_when_all_degenerate(self, cron_env):
        from cron.jobs import create_job, OUTPUT_DIR
        from cron.scheduler_prompt import _inject_context_from

        job_a = create_job(prompt="Upstream", schedule="every 1h")
        job = create_job(prompt="Heartbeat", schedule="every 10m", context_from=job_a["id"])
        out_dir = OUTPUT_DIR / job_a["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "2026-12-07_02-00-00.md").write_text(_framed_archive(_garbage_answer()), encoding="utf-8")

        prompt, injected = _inject_context_from(job, "Report now.")

        assert injected is False
        assert prompt == "Report now."

    def test_unframed_script_archive_is_not_gated(self, cron_env):
        """Whole-document script audits keep their recovery value untouched."""
        from cron.jobs import create_job, OUTPUT_DIR
        from cron.scheduler_prompt import _inject_context_from

        job_a = create_job(prompt="Upstream", schedule="every 1h")
        job = create_job(prompt="Heartbeat", schedule="every 10m", context_from=job_a["id"])
        out_dir = OUTPUT_DIR / job_a["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        line = "ALERT: " + "abcdefghij" * 15
        (out_dir / "2026-12-07_02-00-00.md").write_text(
            "# Cron Job: hb\n\n**Mode:** no_agent (script)\n\n" + "\n".join(line for _ in range(30)),
            encoding="utf-8")

        _, injected = _inject_context_from(job, "Report now.")

        assert injected is True


class TestDegenerateCompletionVerdict:
    """G3 — constants and verdict wiring exist and read cleanly."""

    def test_degenerate_error_constant(self):
        from cron.scheduler_bookkeeping import DEGENERATE_RESPONSE_ERROR

        assert isinstance(DEGENERATE_RESPONSE_ERROR, str)
        assert DEGENERATE_RESPONSE_ERROR.strip()

    def test_gate_wired_in_scheduler(self):
        import inspect

        import cron.scheduler as sched

        src = inspect.getsource(sched.run_job)
        assert "is_repetition_dominated" in src
        assert "DEGENERATE_RESPONSE_ERROR" in src

    def test_gate_wired_in_authority_recovery(self):
        import inspect

        import cron.scheduler_authority as auth

        src = inspect.getsource(auth)
        assert "is_repetition_dominated" in src
        assert "DEGENERATE_RESPONSE_ERROR" in src