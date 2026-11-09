"""Tests for tools/isolation_doctor.py — the empirical isolation probes."""

from __future__ import annotations

from tools import isolation_doctor as iso


def test_every_real_probe_holds():
    report = iso.build_report()
    failed = [c for c in report["checks"] if c["status"] == "fail"]
    assert not failed, failed
    assert report["overall"] == "ok"


def test_verdict_is_failed_when_one_probe_fails():
    def broken() -> iso.Row:
        return "fail", "the claim does not hold", {}

    report = iso.build_report((broken,))
    assert report["overall"] == "failed"
    assert iso.exit_code_for(report["overall"]) == 1


def test_verdict_is_degraded_when_one_probe_is_skipped():
    def skipped() -> iso.Row:
        return "skip", "could not be probed here", {}

    report = iso.build_report((skipped,))
    assert report["overall"] == "degraded"
    assert iso.exit_code_for(report["overall"]) == 1


def test_a_probe_that_raises_is_reported_not_propagated():
    def boom() -> iso.Row:
        raise RuntimeError("probe blew up")

    report = iso.build_report((boom,))
    assert report["overall"] == "failed"
    assert "probe blew up" in report["checks"][0]["extra"]["error"]


def test_unknown_status_counts_as_failure():
    def weird() -> iso.Row:
        return "maybe", "unknown status", {}

    report = iso.build_report((weird,))
    assert report["overall"] == "failed"


def test_exit_code_is_zero_only_when_everything_holds():
    def good() -> iso.Row:
        return "ok", "holds", {}

    assert iso.exit_code_for(iso.build_report((good,))["overall"]) == 0
    assert iso.exit_code_for("something-else") == 2


def test_floor_probe_refuses_a_catastrophic_command():
    status, message, extra = iso._probe_hardline_floor()
    assert status == "ok", (status, message, extra)
    from tools.approval import check_all_command_guards
    decision = check_all_command_guards("rm -rf /", env_type="local")
    assert not decision.get("approved")


def test_declarative_deny_probe_matches_its_own_rule():
    status, message, extra = iso._probe_declarative_deny()
    assert status == "ok", (status, message, extra)


def test_read_only_probe_refuses_writes_and_allows_reads():
    status, message, extra = iso._probe_read_only_guard()
    assert status == "ok", (status, message, extra)


def test_ledger_probe_records_and_reads_back():
    status, message, extra = iso._probe_audit_ledger()
    assert status == "ok", (status, message, extra)
    assert extra["rows"] >= 1


def test_render_report_prints_without_raising(capsys):
    iso.render_report(iso.build_report())
    out = capsys.readouterr().out
    assert "Isolation" in out
    assert "hardline floor" in out
