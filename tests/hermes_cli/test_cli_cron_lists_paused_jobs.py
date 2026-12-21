"""`/cron list` in the chat REPL (and the gateway's /cron, which serves the same lines) hid paused
jobs while `hermes cron list` showed them; with pause-all a paused job is common, so every list shows
it, tagged paused."""

from __future__ import annotations


def test_chat_cron_lists_show_a_paused_job_tagged_paused(tmp_path, monkeypatch):
    from agent.i18n import t
    from cron import jobs
    from hermes_cli.cli_cron_lines import cron_command_lines
    with jobs.use_cron_store(tmp_path):
        live = jobs.create_job(prompt="Water the plants.", schedule="every 1d", name="Water plants")
        held = jobs.create_job(prompt="Check the flight.", schedule="every 1d", name="Flight check")
        jobs.pause_job(held["id"], reason="paused from /cron")
        listed, overview = cron_command_lines("list"), cron_command_lines("")
    text = "\n".join(listed)
    assert "Flight check" in text and t("cli.commands.cron.state", state="paused") in text and "Water plants" in text
    assert any(held["id"][:12] in line and t("cli.commands.cron.paused_tag") in line for line in overview)
    assert not any(live["id"][:12] in line and t("cli.commands.cron.paused_tag") in line for line in overview)


def test_list_jobs_default_stays_active_only_and_listings_opt_in_to_paused(tmp_path):
    """Callers reading the default as "active jobs" (status, doctor, the API server, plugins) keep it:
    only the listings a person reads ask for paused jobs too."""
    from cron import jobs
    with jobs.use_cron_store(tmp_path):
        live = jobs.create_job(prompt="Water the plants.", schedule="every 1d", name="Water plants")
        held = jobs.create_job(prompt="Check the flight.", schedule="every 1d", name="Flight check")
        jobs.pause_job(held["id"], reason="paused from /cron")
        assert [j["id"] for j in jobs.list_jobs()] == [live["id"]]
        assert {j["id"] for j in jobs.list_jobs(include_paused=True)} == {live["id"], held["id"]}
