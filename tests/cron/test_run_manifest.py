"""A scheduled and a manual attempt of one job record the setup they actually ran with.

``run_job`` stamps the digest of the manifest built from the values it hands the agent (model,
provider, toolsets, workdir, delivery) on the attempt's ledger row, whichever door started it.
The preview Run now shows is built by the same code without running anything, so with identical
settings the preview, the scheduled attempt and the manual attempt agree; a change in between
(here: ``agent.disabled_toolsets``) shows as a mismatch before the next run instead of after it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import json

from cron import executions, jobs
from cron.run_preview import preview_run
from cron.scheduler import run_job
from gateway import session_cron
from persistence_assembly import open_persistence, profile_scope

_RUNTIME = {"api_key": "k", "base_url": "https://example.invalid/v1", "provider": "openrouter",
            "api_mode": "chat_completions"}


class _RecordingAgent:
    seen: list[dict] = []

    def __init__(self, *args, **kwargs):
        _RecordingAgent.seen.append(kwargs)
        self.session_id = kwargs.get("session_id")

    def run_conversation(self, user_message, conversation_history=None, task_id=None):
        return {"final_response": "done"}


def _run_attempt(job, home, db, *, scheduled_instant):
    attempt = executions.create_execution(job["id"], source="test", scheduled_instant=scheduled_instant)
    token = session_cron._execution.set(
        (SimpleNamespace(persistence=db), f"cron_{job['id']}_{attempt['id']}", job["id"], attempt["id"]))
    try:
        with patch("cron.scheduler._hermes_home", home), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
             patch("run_agent.AIAgent", _RecordingAgent):
            success, _doc, _final, error = run_job(dict(job), execution_id=attempt["id"])
    finally:
        session_cron._execution.reset(token)
    assert success, error
    return executions.get_execution(attempt["id"])["manifest_digest"]


def test_scheduled_and_manual_attempts_record_the_previewed_setup(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", home / "cron" / "executions.db")
    (home / "config.yaml").write_text(json.dumps({"model": {"default": "test-model", "provider": "openrouter"}}))
    workdir = tmp_path / "repo"
    workdir.mkdir()
    db = open_persistence(profile_scope(home=home))
    _RecordingAgent.seen = []
    try:
        with jobs.use_cron_store(home):
            job = jobs.create_job(prompt="summarize", schedule="0 9 * * 1", name="digest",
                                  deliver="local", enabled_toolsets=["web", "terminal"],
                                  workdir=str(workdir))
            preview = preview_run(job)
            digest = preview["manifest"]["digest"]
            assert preview["manifest"]["acting_toolsets"] == ["terminal"]
            assert preview["matches_last_scheduled"] is None  # nothing recorded yet

            scheduled = _run_attempt(job, home, db, scheduled_instant=job["next_run_at"])
            manual = _run_attempt(job, home, db, scheduled_instant=None)

            assert scheduled == manual == digest
            given = _RecordingAgent.seen[-1]
            assert sorted(set(given["enabled_toolsets"]) - set(given["disabled_toolsets"])) \
                == preview["manifest"]["toolsets"]
            assert preview_run(job)["matches_last_scheduled"] is True

            # A narrower config after the last scheduled run is visible before the next one.
            (home / "config.yaml").write_text(json.dumps({
                "model": {"default": "test-model", "provider": "openrouter"},
                "agent": {"disabled_toolsets": ["terminal"]}}))
            changed = preview_run(job)
            assert changed["manifest"]["acting_toolsets"] == []
            assert changed["matches_last_scheduled"] is False
    finally:
        db.close()
