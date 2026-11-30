"""`hermes cron doctor` re-checks a setup-blocked job instead of repeating a stale fix."""

from hermes_cli import cron


def _blocked_job():
    return {
        "id": "abc123",
        "name": "weekly",
        "provider": "deepseek",
        "model": "anthropic/claude-opus-5.5",
        "last_status": "blocked_config",
        "last_error": "[blocked_config] provider credential missing: Set DEEPSEEK_API_KEY. Set it.",
        "next_run_at": "2026-12-07T08:00:00-08:00",
    }


def test_doctor_says_a_cleared_block_is_fixed_and_keeps_a_live_one(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    still_blocked = cron._cron_doctor_issues_for_job(_blocked_job())[0]
    assert still_blocked.startswith("last run failed: [blocked_config]")

    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-test\n")  # the user adds the key
    cleared = cron._cron_doctor_issues_for_job(_blocked_job())[0]
    assert "fixed now" in cleared and "2026-12-07T08:00:00-08:00" in cleared
    assert "`hermes cron run abc123`" in cleared and "Set it" not in cleared

    # Only credential blocks are re-checked: a skill/MCP block keeps its recorded line.
    skill_block = dict(_blocked_job(), last_error="[blocked_config] skill 'x' is not ready")
    assert cron._cron_doctor_issues_for_job(skill_block)[0].startswith("last run failed:")
