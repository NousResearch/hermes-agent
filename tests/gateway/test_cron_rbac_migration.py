"""Cron origin migration (req 23, design §14): explicit one-time owner takeover + audit."""

import json

import pytest

from cron import jobs as cron_jobs
from gateway.toolset_access import AccessSubject


OWNER = AccessSubject("local", "local:owner", True, "os-process")
MEMBER = AccessSubject("telegram", "123", True, "messaging")


def _config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "todo"], "guest": ["todo"]},
            "subjects": {
                "local": {"local:owner": "owner"},
                "telegram": {"123": "member", "999": "guest"},
            },
        },
        "platform_toolsets": {"cron": ["web", "todo"]},
    }


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(cron_jobs, "load_jobs", lambda: [])
    monkeypatch.setattr(cron_jobs, "save_jobs", lambda jobs: None)
    store = tmp_path / "cron"
    store.mkdir()
    cron_jobs.use_cron_store(store).__enter__() if False else None
    import hermes_cli.config as hc
    monkeypatch.setattr(hc, "load_config", _config)
    return store


def test_takeover_requires_owner_and_is_one_time(tmp_path, monkeypatch):
    import hermes_cli.config as hc
    monkeypatch.setattr(hc, "load_config", _config)
    # In-memory store: create through the real API with a temp cron store context.
    ctx = cron_jobs.use_cron_store(tmp_path)
    ctx.__enter__()
    try:
        job = cron_jobs.create_job(prompt="hello", schedule="every 1h", deliver="local")
        assert not job.get("origin")
        with pytest.raises(PermissionError):
            cron_jobs.adopt_job_origin(job["id"], MEMBER)
        with pytest.raises(PermissionError):
            cron_jobs.adopt_job_origin(job["id"], AccessSubject("local", "local:owner", False, "x"))
        updated = cron_jobs.adopt_job_origin(job["id"], OWNER)
        assert updated["origin"]["platform"] == "local"
        assert updated["origin"]["user_id"] == "local:owner"
        assert updated["origin_platform"] == "local"
        assert updated["last_modified_by"]["subject_id"] == "local:owner"
        assert updated["last_modified_by"]["verified"] is True
        audit_file = tmp_path / "cron" / "origin_migration_audit.jsonl"
        lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["job_id"] == job["id"]
        assert record["owner_subject"]["subject_id"] == "local:owner"
        assert record["new_origin"] == {"platform": "local", "user_id": "local:owner"}
        # One-time only.
        with pytest.raises(ValueError, match="one-time"):
            cron_jobs.adopt_job_origin(job["id"], OWNER)
    finally:
        ctx.__exit__(None, None, None)


def test_legacy_job_without_origin_is_denied_until_taken_over(tmp_path, monkeypatch):
    import hermes_cli.config as hc
    monkeypatch.setattr(hc, "load_config", _config)
    from cron.scheduler import _resolve_cron_enabled_toolsets
    ctx = cron_jobs.use_cron_store(tmp_path)
    ctx.__enter__()
    try:
        job = cron_jobs.create_job(prompt="legacy", schedule="every 1h", deliver="local",
                                   enabled_toolsets=["web", "todo"])
        with pytest.raises(RuntimeError, match="no verified creator identity"):
            _resolve_cron_enabled_toolsets(job, _config())
        cron_jobs.adopt_job_origin(job["id"], OWNER)
        taken = cron_jobs.get_job(job["id"])
        assert sorted(_resolve_cron_enabled_toolsets(taken, _config())) == ["todo", "web"]
    finally:
        ctx.__exit__(None, None, None)


def test_verified_origin_without_modifier_can_be_migrated(tmp_path, monkeypatch):
    """Legacy job with a verified origin but no last_modified_by: run refused, migration allowed."""
    import hermes_cli.config as hc
    monkeypatch.setattr(hc, "load_config", _config)
    from cron.scheduler import _resolve_cron_enabled_toolsets
    ctx = cron_jobs.use_cron_store(tmp_path)
    ctx.__enter__()
    try:
        job = cron_jobs.create_job(
            prompt="legacy-origin", schedule="every 1h", deliver="local",
            origin={"platform": "local", "user_id": "local:owner"},
            enabled_toolsets=["web", "todo"])
        assert "last_modified_by" not in job
        with pytest.raises(RuntimeError, match="last_modified_by") as excinfo:
            _resolve_cron_enabled_toolsets(job, _config())
        assert "origin migration" in str(excinfo.value)
        updated = cron_jobs.adopt_job_origin(job["id"], OWNER)
        # The verified creator is kept; only the missing modifier is supplied.
        assert updated["origin"] == {"platform": "local", "user_id": "local:owner"}
        assert updated["last_modified_by"]["subject_id"] == "local:owner"
        assert updated["last_modified_by"]["verified"] is True
        audit_file = tmp_path / "cron" / "origin_migration_audit.jsonl"
        record = json.loads(audit_file.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert record["migration"] == "modifier_only"
        assert record["new_origin"] == {"platform": "local", "user_id": "local:owner"}
        assert sorted(_resolve_cron_enabled_toolsets(updated, _config())) == ["todo", "web"]
        with pytest.raises(ValueError, match="one-time"):
            cron_jobs.adopt_job_origin(job["id"], OWNER)
    finally:
        ctx.__exit__(None, None, None)
