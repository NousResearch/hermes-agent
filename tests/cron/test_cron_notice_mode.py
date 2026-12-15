"""Per-routine ``notice``: what a connected destination (email, Telegram, ...) receives for a finished
run, independent of where the full report is kept. The Inbox always files the whole report; a
failure notice and every other routine keep today's full delivery."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cron import inbox
from cron.scheduler_delivery import _deliver_result

REPORT = "Quarterly numbers: revenue up 4%. Details follow. " + "x" * 600


def _deliver(job: dict, *, for_failure: bool = False, report: str = REPORT,
             seen: dict | None = None) -> tuple[list, list]:
    """Run one delivery to an Inbox + a verified email address; return (email sends, inbox filings).
    ``seen`` receives the job record as delivery left it (its run-status flags)."""
    from gateway.config import Platform

    pconfig = MagicMock()
    pconfig.enabled = True
    cfg = MagicMock()
    cfg.platforms = {Platform.EMAIL: pconfig}
    filed: list = []
    with patch("gateway.config.load_gateway_config", return_value=cfg), \
         patch("gateway.outbound.send._send_to_platform",
               new=AsyncMock(return_value={"success": True, "message_id": "m1"})) as send, \
         patch("cron.scheduler.load_config", return_value={}), \
         patch.object(inbox, "_run_session", lambda store, job: "cron_run_1"), \
         patch.object(inbox, "file_run", lambda job, content: filed.append(content)), \
         patch("persistence_assembly.open_persistence", lambda scope: object()), \
         patch("persistence_assembly.profile_scope", lambda: None):
        record = {"id": "brief", "name": "Quarterly brief", "execution_id": "cron:brief:1",
                  "deliver": "inbox,email:me@example.com", **job}
        error = _deliver_result(record, report, for_failure=for_failure)
    assert error is None, error
    if seen is not None:
        seen.update(record)
    sent = [call.kwargs.get("content") or call.args[-1] for call in send.call_args_list]
    return sent, filed


def test_link_notice_sends_only_a_link_while_the_inbox_keeps_the_report():
    sent, filed = _deliver({"notice": "link", "wrap_response": False})
    assert filed == [REPORT.strip()]
    assert len(sent) == 1
    assert "hermes://open/cron_run_1" in sent[0]
    assert "revenue up 4%" not in sent[0], "the report must stay in the Inbox"

    preview, _ = _deliver({"notice": "preview", "wrap_response": False})
    assert "hermes://open/cron_run_1" in preview[0] and "revenue up 4%" in preview[0]
    assert "x" * 600 not in preview[0], "a preview is bounded"

    silent, filed = _deliver({"notice": "silent"})
    assert silent == [] and filed == [REPORT.strip()]


@pytest.mark.parametrize("job", [{"notice": None}, {}])
def test_muting_one_routine_leaves_failure_alerts_and_other_routines_intact(job):
    # Another routine (no override) still gets its full report on the connected destination.
    sent, _ = _deliver({**job, "wrap_response": False})
    assert sent == [REPORT]
    # A muted routine's failure alert is not a result notice: it is still sent in full.
    alert, _ = _deliver({"notice": "silent", "wrap_response": False}, for_failure=True)
    assert alert == [REPORT]


def test_notice_override_is_validated_where_jobs_are_stored(tmp_path):
    from cron import jobs
    with jobs.use_cron_store(tmp_path / "cron"):
        with pytest.raises(ValueError, match="notice"):
            jobs.create_job(prompt="p", schedule="every 1h", deliver="inbox", notice="loud")
        with pytest.raises(ValueError, match="inbox"):
            jobs.create_job(prompt="p", schedule="every 1h", deliver="email:me@example.com", notice="link")
        job = jobs.create_job(prompt="p", schedule="every 1h", deliver="inbox,email:me@example.com",
                              notice="link")
        assert jobs.get_job(job["id"])["notice"] == "link"
        with pytest.raises(ValueError, match="inbox"):
            jobs.update_job(job["id"], {"deliver": "email:me@example.com"})
        jobs.update_job(job["id"], {"notice": None})
        assert jobs.get_job(job["id"]).get("notice") is None
        assert jobs.create_job(prompt="p", schedule="every 1h", deliver="email:me@example.com",
                               notice="silent")["notice"] == "silent"


FAKE_KEY = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def test_a_reduced_notice_is_redacted_and_never_fails_on_attachments_it_does_not_send():
    # The routine name rides in the notice, so it must pass the same outward redaction as a report.
    sent, _ = _deliver({"notice": "link", "name": f"Brief {FAKE_KEY}", "wrap_response": False})
    assert FAKE_KEY not in sent[0] and "hermes://open/cron_run_1" in sent[0]
    # A report naming an unsendable file: a link notice sends no attachment, so no media failure.
    with_media = REPORT + "\nMEDIA:/nonexistent/time36/chart.png"
    link, filed = _deliver({"notice": "link", "wrap_response": False}, report=with_media)
    assert len(link) == 1 and filed


def test_a_muted_connected_only_routine_records_suppressed_not_delivered():
    seen: dict = {}
    sent, _ = _deliver({"notice": "silent", "deliver": "email:me@example.com"}, seen=seen)
    assert sent == [] and seen.get("_notification_all_targets_suppressed") is True


def test_muted_destination_needs_no_credentials_but_a_failure_alert_route_still_does():
    from cron.scheduler_preflight import _preflight_check_delivery
    cfg = MagicMock()
    cfg.get_connected_platforms.return_value = []  # email is not configured
    job = {"id": "j", "deliver": "inbox,email:me@example.com", "notice": "silent", "failure_deliver": "local"}
    with patch("gateway.config.load_gateway_config", return_value=cfg):
        assert _preflight_check_delivery(job) is None
        assert "email" in (_preflight_check_delivery({**job, "notice": None}) or "")
        # Failures still follow `deliver` here, so the unconfigured email still blocks.
        assert "email" in (_preflight_check_delivery({**job, "failure_deliver": None}) or "")


def test_notice_survives_a_shared_routine_install_and_is_echoed_after_save():
    from cron.job_args import _format_job
    from cron.job_definition import merge_job_definition
    merged = merge_job_definition({"id": "j", "notice": None}, {"name": "Brief", "notice": "silent"})
    assert merged["notice"] == "silent"
    assert _format_job({"id": "j", "notice": "link"})["notice"] == "link"
