"""Per-job max_turns override: store contract, scheduler precedence, AIAgent wiring.

A cron job may carry its own ``max_turns`` agent iteration ceiling, independent of the global
``agent.max_turns``. A positive int caps the job; explicit unlimited spellings stay unlimited;
empty/invalid stored values warn and fall back to the finite config cap instead of silently
becoming unlimited.
"""

import json
import logging
import sys
from types import SimpleNamespace

import pytest

from cron.jobs import create_job, load_jobs, update_job
from hermes_cli.config import TURN_LIMIT_UNLIMITED


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path / "cron"


def _create(**kw):
    kw.setdefault("prompt", "say hi")
    kw.setdefault("schedule", "every 1h")
    return create_job(**kw)


class TestJobStoreMaxTurns:
    @pytest.mark.parametrize("raw,expected", [(200, 200), ("120", 120), (" 30 ", 30), (30.0, 30)])
    def test_positive_values_normalized(self, tmp_cron_dir, raw, expected):
        job = _create(max_turns=raw)
        assert job["max_turns"] == expected

    @pytest.mark.parametrize("empty", [None, "", "   ", 0, "0"])
    def test_empty_and_zero_mean_unset(self, tmp_cron_dir, empty):
        job = _create(max_turns=empty)
        assert job.get("max_turns") is None

    @pytest.mark.parametrize("bad", [-1, "-5", "abc", True, [3]])
    def test_invalid_rejected_nothing_persisted(self, tmp_cron_dir, bad):
        with pytest.raises(ValueError, match="max_turns"):
            _create(max_turns=bad)
        assert load_jobs() == []

    def test_update_sets_and_clears(self, tmp_cron_dir):
        job = _create(max_turns=5)
        updated = update_job(job["id"], {"max_turns": "8"})
        assert updated["max_turns"] == 8
        assert load_jobs()[0]["max_turns"] == 8
        cleared = update_job(job["id"], {"max_turns": 0})
        assert cleared.get("max_turns") is None

    def test_update_invalid_rejected_stored_untouched(self, tmp_cron_dir):
        job = _create(max_turns=5)
        with pytest.raises(ValueError, match="max_turns"):
            update_job(job["id"], {"max_turns": "bogus"})
        assert load_jobs()[0]["max_turns"] == 5


class TestSchedulerMaxTurns:
    def _setup(self, monkeypatch, job, cfg):
        from cron import scheduler as sched

        monkeypatch.setattr(sched, "_preflight_or_block", lambda *a, **k: "blocked")
        jc = SimpleNamespace(cfg=cfg, model="test-model")
        return sched._resolve_cron_agent_setup(job, "job-1", "job", jc)

    @pytest.mark.parametrize(
        "job_value,expected",
        [
            (200, 200),
            ("120", 120),
            (0, TURN_LIMIT_UNLIMITED),
            (-1, TURN_LIMIT_UNLIMITED),
            ("none", TURN_LIMIT_UNLIMITED),
            ("unlimited", TURN_LIMIT_UNLIMITED),
        ],
    )
    def test_valid_job_value_beats_global(self, monkeypatch, job_value, expected):
        setup = self._setup(monkeypatch, {"max_turns": job_value}, {"agent": {"max_turns": 50}})
        assert setup.max_iterations == expected

    @pytest.mark.parametrize("job_value", [None, "", "   ", "abc", True])
    def test_absent_or_invalid_job_value_falls_back_to_global(self, monkeypatch, caplog, job_value):
        with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            setup = self._setup(monkeypatch, {"id": "abc123", "max_turns": job_value}, {"agent": {"max_turns": 50}})
        assert setup.max_iterations == 50
        if job_value not in (None,):
            assert any("invalid stored max_turns" in r.message for r in caplog.records)

    def test_invalid_falls_back_to_top_level_config(self, monkeypatch):
        setup = self._setup(monkeypatch, {"max_turns": "abc"}, {"agent": {}, "max_turns": 70})
        assert setup.max_iterations == 70

    def test_invalid_with_no_global_falls_back_to_unlimited(self, monkeypatch):
        setup = self._setup(monkeypatch, {"max_turns": "abc"}, {})
        assert setup.max_iterations == TURN_LIMIT_UNLIMITED


class TestAIAgentReceivesResolvedMaxTurns:
    def test_resolved_budget_reaches_aiagent_constructor(self, monkeypatch):
        from cron import scheduler as sched

        monkeypatch.setattr(sched, "_preflight_or_block", lambda *a, **k: None)
        monkeypatch.setattr(sched, "_resolve_job_runtime", lambda *a, **k: ({"provider": "test"}, "test-model"))
        monkeypatch.setattr(sched, "_resolve_job_reasoning_config", lambda *a, **k: None)
        monkeypatch.setattr(sched, "_job_fallback_chain", lambda *a, **k: None)
        monkeypatch.setattr(sched, "_load_credential_pool", lambda *a, **k: None)
        monkeypatch.setattr(sched, "_init_cron_mcp_tools", lambda *a, **k: None)

        captured = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        jc = SimpleNamespace(cfg={"agent": {"max_turns": 50}}, model="test-model")
        job = {"id": "job-1", "name": "job", "max_turns": 200}
        setup = sched._resolve_cron_agent_setup(job, "job-1", "job", jc)
        assert setup.max_iterations == 200

        sched._construct_cron_agent(
            FakeAgent, job, jc.cfg, setup,
            workdir="/tmp", session_id="session-1", session_db=None,
        )
        assert captured["max_iterations"] == 200


class TestMaxTurnsToolAndCli:
    def test_tool_creates_and_clears_max_turns(self, tmp_cron_dir):
        from tools.cronjob_tools import cronjob

        created = json.loads(cronjob(action="create", prompt="hi", schedule="every 1h", max_turns=30))
        assert created["job"]["max_turns"] == 30
        job_id = created["job"]["job_id"]
        assert load_jobs()[0]["max_turns"] == 30
        updated = json.loads(cronjob(action="update", job_id=job_id, max_turns=0))
        assert "max_turns" not in updated["job"]
        assert load_jobs()[0].get("max_turns") is None

    def test_cli_parser_accepts_max_turns(self):
        import argparse

        from hermes_cli.subcommands.cron import build_cron_parser

        parser = argparse.ArgumentParser(prog="hermes")
        sub = parser.add_subparsers(dest="command")
        build_cron_parser(sub, cmd_cron=lambda args: None)
        created = parser.parse_args(["cron", "create", "every 1h", "hi", "--max-turns", "30"])
        assert created.max_turns == 30
        edited = parser.parse_args(["cron", "edit", "job-1", "--max-turns", "0"])
        assert edited.max_turns == 0

    def test_dashboard_create_model_and_update_allowlist(self):
        from hermes_cli import web_models
        from hermes_cli.web_routers.cron import _DASHBOARD_UPDATABLE_FIELDS

        body = web_models.CronJobCreate(schedule="every 1h", prompt="hi", max_turns=30)
        assert body.max_turns == 30
        assert "max_turns" in _DASHBOARD_UPDATABLE_FIELDS
