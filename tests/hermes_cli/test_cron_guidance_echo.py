"""The text CLI echoes the create/update guidance notes.

The cronjob tool response has always carried ``guidance`` (monitor-mode semantics,
deliver-target pitfalls, the forever-interval lifetime warning); the ``hermes cron create``
and ``hermes cron edit`` text output dropped it, so a terminal user never saw warnings the
agent sees. These tests pin the echo contract on the renderers.
"""

import argparse

from hermes_cli import cron as cron_cli


def _fake_result(guidance):
    return {
        "success": True, "job_id": "abc123", "name": "verifier", "schedule": "every 8m",
        "repeat": "forever", "next_run_at": "2026-12-06T08:05:09-05:00",
        "job": {"job_id": "abc123", "name": "verifier", "schedule": "every 8m",
                "skills": [], "enabled": True},
        "guidance": guidance,
    }


_CREATE_ARGS = argparse.Namespace(
    schedule="8m", prompt="check", skill=None, skills=None, no_agent=False, name=None,
    deliver="origin", repeat=None, paused=False, paused_reason=None)

_EDIT_ARGS = argparse.Namespace(
    job_id="abc123", schedule="8m", prompt=None, skill=None, skills=None, no_agent=None,
    add_skills=None, remove_skills=None, clear_skills=False, deliver=None, repeat=None,
    paused=None, paused_reason=None)

_WARNING = ("⚠ Lifetime check: this job repeats forever — every 8m to telegram:5555 "
            "— and will keep messaging that chat until it is removed.")


def test_create_prints_guidance_notes(monkeypatch, capsys):
    monkeypatch.setattr(cron_cli, "_cron_api", lambda **kw: _fake_result([_WARNING]))
    monkeypatch.setattr(cron_cli, "_warn_if_gateway_not_running", lambda: None)
    assert cron_cli.cron_create(_CREATE_ARGS) == 0
    out = capsys.readouterr().out
    assert f"Note: {_WARNING}" in out


def test_edit_prints_guidance_notes(monkeypatch, capsys):
    monkeypatch.setattr(cron_cli, "_cron_api", lambda **kw: _fake_result([_WARNING]))
    from cron import jobs as cron_jobs
    monkeypatch.setattr(cron_jobs, "resolve_job_ref", lambda ref: {"id": ref, "name": "v",
                                                                   "skills": []})
    assert cron_cli.cron_edit(_EDIT_ARGS) == 0
    out = capsys.readouterr().out
    assert f"Note: {_WARNING}" in out


def test_no_notes_prints_nothing(monkeypatch, capsys):
    monkeypatch.setattr(cron_cli, "_cron_api", lambda **kw: _fake_result([]))
    monkeypatch.setattr(cron_cli, "_warn_if_gateway_not_running", lambda: None)
    assert cron_cli.cron_create(_CREATE_ARGS) == 0
    assert "Note:" not in capsys.readouterr().out
