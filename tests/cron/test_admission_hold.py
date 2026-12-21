"""Non-admission holds: a drain refusal and a boot-vs-disk code skew never book ``failed``.

Contract (design t_06dec010 §2 steps 6-7): the gateway owner's own drain refusal
(``GatewayUnavailableError(state=='draining')`` or an RPC/authority refusal naming a drain)
is a provable non-admission — zero side effects — so the firer HOLDS it (typed
``CronAdmissionHeld``), the execution row closes ``cancelled`` instead of ``failed``, and a
recurring job parks the bounded re-run ladder so the fire recovers once the gateway is
ready. The boot-vs-disk skew guard holds a fire whose gateway never imported the checkout
now on disk, naming both SHAs, and FAILS OPEN whenever no SHA is available. A genuine
failure (non-drain unavailability) still books failed.
"""

import json
import uuid

import pytest

from cron import unreachable_retry as ur
from cron.executions import create_execution, get_execution
from cron.jobs import create_job, get_job
from cron.scheduler_authority import (CODE_SKEW_HOLD_CLASS, CronAdmissionHeld,
                                      run_canonical_job)
from cron.scheduler_bookkeeping import record_admission_hold
from gateway import boot_identity
from hermes_cli.gateway_client import GatewayUnavailableError
from persistence.core.errors import AuthorityRefusal


@pytest.fixture
def tmp_cron_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


class _ConnectBoom:
    """``connect_gateway`` async context manager that refuses on enter with *exc*."""

    def __init__(self, exc):
        self.exc = exc

    async def __aenter__(self):
        raise self.exc

    async def __aexit__(self, *args):
        return False


def _stub_connect(monkeypatch, exc):
    monkeypatch.setattr("gateway.session_cron.owner_for_home", lambda home: None)
    monkeypatch.setattr("hermes_cli.gateway_client.connect_gateway",
                        lambda *a, **k: _ConnectBoom(exc))


# ---------------------------------------------------------------- drain refusal (A1)


def test_draining_verdict_holds_instead_of_booking_failed(tmp_cron_home, monkeypatch):
    """The connect-path drain refusal (the 2026-12-20 incident class) raises the typed hold
    at the booking site; nothing is booked, and the recurring job parks the drain ladder."""
    job = create_job("nightly report", "every 24h")
    _stub_connect(monkeypatch,
                  GatewayUnavailableError("Gateway draining: update_paused", "draining"))

    with pytest.raises(CronAdmissionHeld) as held:
        run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert held.value.held_class == ur.GATEWAY_DRAINING_CAUSE
    assert "Gateway draining" in held.value.held_message
    # Nothing booked at the firing site: the hold carries the recovery (booked in
    # test_hold_bookkeeping... via record_admission_hold).
    assert get_job(job["id"]).get(ur.STATE_KEY) is None


def test_non_draining_unavailability_still_books_failed(tmp_cron_home, monkeypatch):
    """A genuine unavailability (``starting``, past the deadline) is NOT a drain: it keeps
    booking failed — the alerting contract for real failures is unchanged."""
    job = create_job("nightly report", "every 24h")
    _stub_connect(monkeypatch, GatewayUnavailableError("gateway not ready", "starting"))

    result = run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert result[0] is False
    assert "FAILED" in result[1]
    assert get_job(job["id"]).get(ur.STATE_KEY) is None


def test_draining_ladder_is_bounded_two_rungs_then_schedule(tmp_cron_home):
    """The drain ladder re-fires at 5/15 minutes (one rung per held occurrence, the
    production record_admission_hold path), then defers to the schedule — the ops sweeper
    (hermes-profile-ops cron-refire) is the long-window backstop."""
    job = create_job("nightly report", "every 24h")
    job_id = job["id"]
    delays = ur.GATEWAY_DRAINING_RETRY_DELAYS_SECONDS
    assert delays == (300, 900)
    hold = CronAdmissionHeld(ur.GATEWAY_DRAINING_CAUSE, "gateway draining: update_paused")
    for attempt in range(1, len(delays) + 1):
        record_admission_hold(job, create_execution(job_id, source="direct")["id"], hold)
        j = get_job(job_id)
        assert j[ur.STATE_KEY]["attempt"] == attempt
        assert j[ur.STATE_KEY]["cause"] == ur.GATEWAY_DRAINING_CAUSE
    # Exhausted: the next hold clears the ladder and keeps the natural schedule.
    record_admission_hold(job, create_execution(job_id, source="direct")["id"], hold)
    j = get_job(job_id)
    assert j.get(ur.STATE_KEY) is None


def test_is_draining_refusal_truth_table():
    assert ur.is_draining_refusal(GatewayUnavailableError("Gateway draining: x", "draining"))
    assert not ur.is_draining_refusal(GatewayUnavailableError("not ready", "starting"))
    assert not ur.is_draining_refusal(GatewayUnavailableError("retired", "retired"))
    assert ur.is_draining_refusal(AuthorityRefusal("runtime_draining"))
    assert ur.is_draining_refusal(AuthorityRefusal("runtime_retired"))
    assert not ur.is_draining_refusal(AuthorityRefusal("session_busy"))
    assert not ur.is_draining_refusal(ConnectionError("dns"))


def test_hold_bookkeeping_closes_cancelled_never_failed_and_parks_ladder(tmp_cron_home):
    """The hold branch's bookkeeping: execution row ``cancelled`` (never ``failed``),
    ``last_fire_error`` names the hold, ladder parked for recovery."""
    job = create_job("nightly report", "every 24h")
    execution_id = create_execution(job["id"], source="direct")["id"]
    hold = CronAdmissionHeld(ur.GATEWAY_DRAINING_CAUSE, "gateway draining: update_paused")

    record_admission_hold(job, execution_id, hold)

    row = get_execution(execution_id)
    assert row["status"] == "cancelled"
    assert "draining" in (row["error"] or "")
    j = get_job(job["id"])
    assert j["last_fire_error"]["detail"].startswith("gateway draining")
    assert j[ur.STATE_KEY]["cause"] == ur.GATEWAY_DRAINING_CAUSE


# ---------------------------------------------------------------- code skew guard (B2)


def _write_boot_sha(home, sha):
    path = home / "gateway" / boot_identity._BOOT_SHA_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sha": sha}), encoding="utf-8")


def test_skew_holds_with_typed_message_naming_both_shas(tmp_cron_home, monkeypatch):
    """Boot SHA != disk HEAD: the fire is held (never failed), naming both SHAs; no ladder
    parks — the mismatch outlives any rung until a restart."""
    job = create_job("nightly report", "every 24h")
    before = get_job(job["id"])["next_run_at"]
    _write_boot_sha(tmp_cron_home, "a" * 40)
    monkeypatch.setattr("hermes_cli.version_info.installed_commit_sha", lambda: "b" * 40)

    with pytest.raises(CronAdmissionHeld) as held:
        run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert held.value.held_class == CODE_SKEW_HOLD_CLASS
    assert "a" * 12 in held.value.held_message
    assert "b" * 12 in held.value.held_message

    j = get_job(job["id"])
    assert j.get(ur.STATE_KEY) is None  # skew parks no ladder
    assert j["next_run_at"] == before


def test_skew_guard_fails_open_without_a_sha(tmp_cron_home, monkeypatch):
    """No boot capture, no disk SHA, or an explicit remote gateway: the guard says nothing
    and admission proceeds (a held fleet is worse than a stale one)."""
    job = create_job("nightly report", "every 24h")
    _stub_connect(monkeypatch, GatewayUnavailableError("not ready", "starting"))

    # No boot capture at all.
    result = run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert result[0] is False and "FAILED" in result[1]

    # Boot capture present, disk SHA unresolvable.
    _write_boot_sha(tmp_cron_home, "a" * 40)
    monkeypatch.setattr("hermes_cli.version_info.installed_commit_sha", lambda: None)
    result = run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert result[0] is False and "FAILED" in result[1]

    # Skewed SHAs, but an explicit remote gateway: the local checkout says nothing.
    monkeypatch.setattr("hermes_cli.version_info.installed_commit_sha", lambda: "b" * 40)
    monkeypatch.setenv("HERMES_TUI_GATEWAY_URL", "http://remote:8642")
    assert boot_identity.skew_refusal() is None
    result = run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert result[0] is False and "FAILED" in result[1]


def test_matching_shas_do_not_hold(tmp_cron_home, monkeypatch):
    job = create_job("nightly report", "every 24h")
    _write_boot_sha(tmp_cron_home, "a" * 40)
    monkeypatch.setattr("hermes_cli.version_info.installed_commit_sha", lambda: "a" * 40)
    _stub_connect(monkeypatch, GatewayUnavailableError("not ready", "starting"))

    result = run_canonical_job(job, execution_id=uuid.uuid4().hex)
    assert result[0] is False and "FAILED" in result[1]  # admission reached, not held


def test_boot_capture_roundtrip_and_fail_open(tmp_cron_home, monkeypatch):
    """capture_boot_sha writes the boot SHA once (gateway start); a failing capture never
    raises and leaves the guard fail-open."""
    monkeypatch.setattr("hermes_cli.version_info.read_checkout_sha", lambda: "c" * 40)
    boot_identity.capture_boot_sha()
    assert boot_identity.read_boot_sha() == "c" * 40

    (tmp_cron_home / "gateway" / boot_identity._BOOT_SHA_FILENAME).unlink()
    monkeypatch.setattr("hermes_cli.version_info.read_checkout_sha",
                        lambda: (_ for _ in ()).throw(OSError("no git")))
    boot_identity.capture_boot_sha()  # must not raise
    assert boot_identity.read_boot_sha() is None