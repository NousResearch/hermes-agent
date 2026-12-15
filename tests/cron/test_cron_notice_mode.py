"""Per-routine ``notice``: what a connected destination (email, Telegram, ...) receives for a finished
run, independent of where the full report is kept. The Inbox always files the whole report; a
failure notice and every other routine keep today's full delivery."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cron import inbox
from cron.scheduler_delivery import _deliver_result

REPORT = "Quarterly numbers: revenue up 4%. Details follow. " + "x" * 600


def _deliver(job: dict, *, for_failure: bool = False) -> tuple[list, list]:
    """Run one delivery to an Inbox + a verified email address; return (email sends, inbox filings)."""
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
        error = _deliver_result({"id": "brief", "name": "Quarterly brief", "execution_id": "cron:brief:1",
                                 "deliver": "inbox,email:me@example.com", **job}, REPORT,
                                for_failure=for_failure)
    assert error is None, error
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
