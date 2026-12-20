"""Attribute-class cron failures under code skew name the stale gateway (#95294 sibling).

Field incident: `hermes update` pulled the repo while the gateway's in-band restart waited
out live work that never went idle, so the gateway kept serving the pre-pull checkout.
Agent cron jobs then died with `AttributeError: 'AIAgent' object has no attribute
'_adopted_turn'` — a mixed-``sys.modules`` failure (fresh caller against a stale cached
class) whose shape is not an ImportError, so the #95294 skew hint never fired and the
delivered copy read like a code bug. The hint is gated on the boot-vs-disk skew the
gateway already knows, not on the error's shape alone.
"""

from cron import scheduler
from cron.scheduler import _summarize_cron_failure_for_delivery

ATTRIBUTE_ERROR = "AttributeError: 'AIAgent' object has no attribute '_adopted_turn'"


def test_attribute_error_with_skew_names_shas_and_the_restart_command(monkeypatch):
    monkeypatch.setattr(
        scheduler,
        "_detect_gateway_code_skew",
        lambda: ("e5a1e6ca37", "a6a705983d"),
    )
    job = {"name": "daily-report", "id": "58f1f9a0b0"}
    msg = _summarize_cron_failure_for_delivery(job, ATTRIBUTE_ERROR)
    # The raw error text (with the missing symbol) must survive — the hint is
    # APPENDED, never a replacement.
    assert "_adopted_turn" in msg
    assert "stale code" in msg
    assert "booted on e5a1e6ca37" in msg
    assert "disk is at a6a705983d" in msg
    assert "hermes gateway restart" in msg


def test_attribute_error_without_skew_stays_a_plain_message(monkeypatch):
    """No skew (or non-git install): message is byte-identical to today's."""
    monkeypatch.setattr(scheduler, "_detect_gateway_code_skew", lambda: None)
    job = {"name": "daily-report", "id": "58f1f9a0b0"}
    msg = _summarize_cron_failure_for_delivery(job, ATTRIBUTE_ERROR)
    assert "_adopted_turn" in msg
    assert "stale code" not in msg
    assert "hermes gateway restart" not in msg


def test_no_agent_script_attribute_error_never_blames_gateway_skew(monkeypatch):
    """A no_agent script runs in a fresh process — its AttributeError is the
    script's own problem and must reach the generic cleaner untouched."""
    monkeypatch.setattr(
        scheduler,
        "_detect_gateway_code_skew",
        lambda: ("aaaa111111", "bbbb222222"),
    )
    job = {"name": "disk-watchdog", "id": "ddd444", "no_agent": True}
    msg = _summarize_cron_failure_for_delivery(
        job, "AttributeError: 'Foo' object has no attribute 'bar'"
    )
    assert "stale code" not in msg
    assert "hermes gateway restart" not in msg