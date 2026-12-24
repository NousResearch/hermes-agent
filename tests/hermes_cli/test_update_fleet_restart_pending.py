"""Interrupted-update fleet-restart obligation (#95294 parts 1+2).

A ``hermes update`` killed after git pull advanced HEAD but before the
fleet restart left running gateways on stale code. The next update said
"Already up to date" and skipped restart. These tests cover:

- ``fleet_restart_pending`` marker written after HEAD advances, cleared
  after a successful (or no-op) fleet restart
- interrupt between pull and restart leaves the marker
- next ``hermes update`` with git already up to date still runs the
  pending restart when the marker OR a skewed unfinished latest.json is
  present

No live gateway, no network. Git and restart are mocked.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hermes_cli import main as hermes_main
from hermes_cli import main_web_build
from hermes_cli import main_install_repair
from hermes_cli import update_cmd
from hermes_cli import update_cmd_fleet
from hermes_cli.update_receipt import COMMAND_BOUNDARY_STOP_REASON
from hermes_constants import get_hermes_home
import hermes_cli.update_host_obligation as host_obligation
from gateway import host_rendezvous

pytestmark = pytest.mark.usefixtures("isolated_source_completion")


def _make_up_to_date_side_effect(sha="abc123"):
    """Simulate git commands where origin is already at HEAD."""

    def side_effect(cmd, **kwargs):
        joined = " ".join(str(c) for c in cmd)

        if "rev-parse" in joined and "--abbrev-ref" in joined:
            return SimpleNamespace(returncode=0, stdout="main\n", stderr="")

        if "rev-list" in joined:
            return SimpleNamespace(returncode=0, stdout="0\n", stderr="")

        if joined.endswith(("rev-parse -q --verify HEAD^{commit}", "rev-parse -q --verify origin/main^{commit}")):
            return SimpleNamespace(returncode=0, stdout=f"{sha.ljust(40, '0')}\n", stderr="")

        if joined.endswith("rev-parse HEAD"):
            return SimpleNamespace(returncode=0, stdout=f"{sha}\n", stderr="")

        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return side_effect


# Full object names: the pull refuses a target that does not resolve to one (F17).
PRE_SHA, POST_SHA = "abc123" + "0" * 34, "def456" + "0" * 34


def _make_head_moved_side_effect(pre_sha=PRE_SHA, post_sha=POST_SHA):
    """Simulate git commands where HEAD advances from pre_sha to post_sha."""
    advanced = False

    def side_effect(cmd, **kwargs):
        nonlocal advanced
        joined = " ".join(str(c) for c in cmd)

        if "merge --ff-only" in joined:
            advanced = True
        if "rev-parse" in joined and "--abbrev-ref" in joined:
            return SimpleNamespace(returncode=0, stdout="main\n", stderr="")

        if "rev-list" in joined:
            return SimpleNamespace(returncode=0, stdout="3\n", stderr="")

        if "rev-parse -q --verify" in joined:  # the pull's resolved target
            return SimpleNamespace(returncode=0, stdout=f"{post_sha}\n", stderr="")

        if joined.endswith("rev-parse HEAD"):
            return SimpleNamespace(returncode=0, stdout=f"{post_sha if advanced else pre_sha}\n", stderr="")

        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return side_effect





def _patch_update_deps(monkeypatch, tmp_path, run_side_effect):
    """Isolate machine maintenance while exercising interrupted fleet updates."""
    monkeypatch.setattr(hermes_main.subprocess, "run", run_side_effect)
    # The update's git (the commit point's target resolve, the move itself) goes through the custody
    # runner; off Windows it calls subprocess.run, on Windows a job-bound Popen the fake above
    # would miss. Fake the runner itself so the seam holds on every OS.
    from hermes_cli import update_custody

    monkeypatch.setattr(update_custody, "run",
                        lambda argv, *, inherit_lock=False, **kw: run_side_effect(list(argv), **kw))
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(update_cmd, "_prepare_updated_checkout", lambda *a, **k: None)
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(hermes_main, "_resolve_update_branch", lambda args: "main")
    monkeypatch.setattr(hermes_main, "_is_windows", lambda: False)
    monkeypatch.setattr(main_install_repair, "_is_windows", lambda: False)
    monkeypatch.setattr(
        update_cmd, "_restart_macos_launchd_gateways", lambda *a, **k: None
    )
    monkeypatch.setattr(
        update_cmd_fleet, "_restart_macos_launchd_gateways", lambda *a, **k: None
    )
    monkeypatch.setattr(
        hermes_main,
        "_get_origin_url",
        lambda *a, **k: "https://github.com/NousResearch/hermes-agent.git",
    )
    monkeypatch.setattr(update_cmd, "_is_fork", lambda *a, **k: False)
    monkeypatch.setattr(
        hermes_main, "_stash_local_changes_if_needed", lambda *a, **k: None
    )
    monkeypatch.setattr(hermes_main, "_clear_bytecode_cache", lambda *a, **k: 0)
    monkeypatch.setattr(
        hermes_main, "_record_bytecode_fingerprint", lambda *a, **k: None
    )
    monkeypatch.setattr(
        main_web_build, "_record_bytecode_fingerprint", lambda *a, **k: None
    )
    monkeypatch.setattr(hermes_main, "_run_pre_update_backup", lambda *a, **k: None)
    monkeypatch.setattr(
        hermes_main, "_pause_windows_gateways_for_update", lambda: None
    )
    monkeypatch.setattr(
        hermes_main, "_resume_windows_gateways_after_update", lambda *a, **k: None
    )
    # _install_hangup_protection wraps sys.stdout in a mirror stream that
    # survives the test and breaks later capsys captures — no-op it.
    monkeypatch.setattr(
        hermes_main,
        "_install_hangup_protection",
        lambda gateway_mode=False: {
            "prev_stdout": None, "prev_stderr": None,
            "log_file": None, "installed": False,
        },
    )
    monkeypatch.setattr(hermes_main, "_finalize_update_output", lambda *a, **k: None)
    # _check_and_apply_config_migration → _run_migrate_config_fresh →
    # _reload_config_modules() force-reloads hermes_cli.config via
    # importlib, replacing the module object pytest's capsys + the config
    # tests' patches target. No-op the reload so the config module stays
    # stable for later tests in the same process.
    monkeypatch.setattr(
        "hermes_cli.update_cmd._reload_config_modules",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **k: None,
    )
    # The startup version-info probe runs git rev-parse HEAD (and the
    # result is cached per-process, so whether it runs depends on test
    # order). Mock it so the head-moved mock's call counting only sees the
    # update flow's own pre/post captures.
    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda *a, **k: SimpleNamespace(),
    )
    monkeypatch.setattr(update_cmd, "_purge_stale_hermes_modules", lambda: None)
    monkeypatch.setattr(hermes_main, "_purge_stale_hermes_modules", lambda: None)

    import hermes_cli.gateway as hermes_gateway

    monkeypatch.setattr(
        hermes_gateway, "find_gateway_pids", lambda **_kwargs: []
    )
    monkeypatch.setattr(hermes_gateway, "supports_systemd_services", lambda: False)
    monkeypatch.setattr(
        hermes_gateway, "find_profile_gateway_processes", lambda *a, **k: []
    )
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **k: [],
    )
    monkeypatch.setattr(
        "hermes_cli.update_inventory.collect_runtime_inventory",
        lambda: SimpleNamespace(runtimes=[], to_dict=dict),
    )
    # The restart phase imports discovery fns fresh after
    # _purge_stale_hermes_modules (the update reloads code in-place), so
    # module-attr mocks are lost; stub os.kill so the conftest live-system
    # guard never fires on real pids. No gateways are expected, so the
    # post-restart fleet matrix must not demand rows.
    import os as _os_mod

    monkeypatch.setattr(_os_mod, "kill", lambda *a, **k: None)
    monkeypatch.setattr(
        hermes_main, "_fleet_probe_expected_runtimes", lambda *a, **k: False
    )


def _update_args():
    return SimpleNamespace(branch=None, yes=False, force=False, force_venv=False)


# ---------------------------------------------------------------------------
# Marker helpers
# ---------------------------------------------------------------------------


def test_obligation_round_trip_is_host_scoped():
    """The obligation is one record per HOST (beside the host rendezvous record), not per home."""
    path = host_obligation.host_obligation_path()
    assert path.parent == host_rendezvous.host_state_dir()
    assert not path.exists()

    update_cmd._write_fleet_restart_pending_marker(expected_sha="abc123")
    assert update_cmd_fleet._fleet_restart_obligation_armed()
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["expected_sha"] == "abc123"
    assert record["pid"] and record["started"]
    assert not (get_hermes_home() / "fleet_restart_pending").exists()

    update_cmd._clear_fleet_restart_pending_marker()
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_pending_needed_when_marker_exists():
    update_cmd._write_fleet_restart_pending_marker()
    assert update_cmd._pending_fleet_restart_needed() is True
    update_cmd._clear_fleet_restart_pending_marker()
    assert update_cmd._pending_fleet_restart_needed() is False


def test_pending_needed_when_unfinished_receipt_runtime_sha_skews(monkeypatch):
    disk_sha = "e" * 40
    old_sha = "7" * 40
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: disk_sha)
    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: disk_sha)

    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "exit_code": 1,
                "stop_reason": "KeyboardInterrupt: ",
                "outcome": "failed",
                "plan": {
                    "expected_sha": disk_sha,
                    "runtimes": [
                        {
                            "kind": "gateway",
                            "profile": "default",
                            "pid": 2111768,
                            "supervisor": "systemd",
                            "code_sha": old_sha,
                            "restart_via": "systemd",
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    assert update_cmd._pending_fleet_restart_needed() is True


def test_successful_receipt_with_pre_update_plan_shas_does_not_retrigger(
    monkeypatch,
):
    """A completed update's plan.runtimes are pre-pull SHAs — not a catch-up."""
    disk_sha = "n" * 40
    old_sha = "o" * 40
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: disk_sha)
    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: disk_sha)

    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "exit_code": 0,
                "outcome": "success",
                "plan": {
                    "expected_sha": old_sha,
                    "runtimes": [
                        {
                            "kind": "gateway",
                            "profile": "default",
                            "pid": 1,
                            "code_sha": old_sha,
                        }
                    ],
                },
                "fleet": [
                    {
                        "profile": "default",
                        "pid": 2,
                        "code_sha": disk_sha,
                        "state": "current",
                    }
                ],
                "gateway_restart": {"incomplete": False},
            }
        ),
        encoding="utf-8",
    )

    assert update_cmd._pending_fleet_restart_needed() is False


def test_successful_command_boundary_receipt_without_fleet_does_not_retrigger(
    monkeypatch,
):
    """A normal command-boundary stop is not an interrupted update."""
    disk_sha = "n" * 40
    old_sha = "o" * 40
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: disk_sha)
    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: disk_sha)

    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "exit_code": 0,
                "outcome": "success",
                "stop_reason": COMMAND_BOUNDARY_STOP_REASON,
                "plan": {
                    "expected_sha": old_sha,
                    "runtimes": [
                        {
                            "kind": "gateway",
                            "profile": "default",
                            "pid": 1,
                            "code_sha": old_sha,
                        }
                    ],
                },
                "fleet": [],
                "gateway_restart": {},
            }
        ),
        encoding="utf-8",
    )

    assert update_cmd._pending_fleet_restart_needed() is False


@pytest.mark.parametrize(
    ("receipt", "unfinished"),
    [
        pytest.param({"outcome": "success", "exit_code": 0, "stop_reason": "sys.exit(0)"}, False, id="success-sys-exit-0"),
        pytest.param({"outcome": "success", "stop_reason": "KeyboardInterrupt: "}, False, id="success-no-exit-code"),
        pytest.param({"exit_code": 0, "stop_reason": "sys.exit(0)"}, False, id="exit-0-no-outcome"),
        # update_contract writes {"outcome": "refused", "stop_reason": <code>} with no exit_code;
        # the stop_reason clause is what keeps that receipt unfinished.
        pytest.param({"outcome": "refused", "stop_reason": "not_updatable_in_place"}, True, id="refused-stop-reason-only"),
        pytest.param({"outcome": "failed", "exit_code": 1, "stop_reason": "KeyboardInterrupt: "}, True, id="failed-interrupt"),
    ],
)
def test_stop_reason_only_marks_unfinished_when_nothing_vouches_for_success(receipt, unfinished):
    assert update_cmd._receipt_looks_unfinished(receipt) is unfinished


def test_stale_fleet_matrix_on_latest_receipt_is_pending(monkeypatch):
    disk_sha = "n" * 40
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: disk_sha)
    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: disk_sha)

    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "outcome": "partial",
                "exit_code": 1,
                "fleet": [
                    {
                        "profile": "default",
                        "pid": 9,
                        "code_sha": "s" * 40,
                        "state": "stale",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert update_cmd._pending_fleet_restart_needed() is True


# ---------------------------------------------------------------------------
# cmd_update integration (mocked git / restart)
# ---------------------------------------------------------------------------


def test_marker_written_after_pull_cleared_after_successful_restart(
    monkeypatch, tmp_path, capsys
):
    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_head_moved_side_effect())

    wrote = []
    orig = update_cmd._write_fleet_restart_pending_marker

    def _spy(*, expected_sha="", runtimes=None):
        orig(expected_sha=expected_sha, runtimes=runtimes)
        wrote.append(update_cmd_fleet._fleet_restart_obligation_armed())

    monkeypatch.setattr(update_cmd, "_write_fleet_restart_pending_marker", _spy)

    hermes_main.cmd_update(args)

    assert wrote == [True], "marker must exist immediately after HEAD advances"
    assert not update_cmd_fleet._fleet_restart_obligation_armed()
    out = capsys.readouterr().out
    assert "✓ Code updated!" in out


def test_clean_update_escalates_surviving_serve_as_unaccounted(
    monkeypatch, tmp_path, capsys
):
    """#100479 end to end: the plan inventoried a gateway (restarted through
    ``hermes-gateway.service``) and an unmanaged ``serve`` on the same
    default profile. The serve survives the update as the SAME process, so
    the update must (1) warn, (2) reconcile it as ``unaccounted`` instead of
    borrowing the gateway's restart, and (3) under contract C3 (the code is
    committed) end ``success`` with an owed ``gateway_restart`` follow-up and
    the restart obligation still armed — never a silent clean success."""
    from hermes_cli.update_inventory import (
        RuntimeRecord, UpdatePlan, _restart_mechanism,
    )
    import hermes_cli.update_inventory as ui

    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_head_moved_side_effect())

    plan = UpdatePlan()
    plan.runtimes = [
        RuntimeRecord(kind="gateway", profile="default", pid=4444,
                      supervisor="systemd",
                      restart_via=_restart_mechanism("systemd", "default")),
        RuntimeRecord(kind="serve", profile="default", pid=5555,
                      supervisor="manual-serve",
                      restart_via=_restart_mechanism("manual-serve", "default"),
                      detail={"create_time": 1000.0}),
    ]
    monkeypatch.setattr(ui, "collect_runtime_inventory", lambda: plan)
    # The restart phase's own bookkeeping says the gateway unit restarted
    # (systemd branch is stubbed off in _patch_update_deps, so feed it here).
    real_match = ui.match_runtime_outcomes

    def _match(p, **kw):
        kw["restarted_services"] = list(kw.get("restarted_services") or []) + [
            "hermes-gateway.service"
        ]
        return real_match(p, **kw)

    monkeypatch.setattr(ui, "match_runtime_outcomes", _match)
    # The gateway leg answers the fleet probe on the new code (otherwise the
    # verifier polls its full no-rows window, ~2 min of wall clock).
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **_k: [{"profile": "default", "pid": 4444, "code_sha": POST_SHA,
                       "code_version": "0.21.0", "state": "current"}],
    )
    # Real survivor probe semantics against a fake ledger: pid 5555 is still
    # the same incarnation the plan recorded.
    import hermes_cli.process_identity as pi

    monkeypatch.setattr(
        pi, "ledger_entries",
        lambda **_k: [{"pid": 5555, "purpose": "serve", "create_time": 1000.0}],
    )

    # Was SystemExit(1): the committed update no longer fails (contract C3).
    hermes_main.cmd_update(args)

    out = capsys.readouterr().out
    # (1) still warned, unchanged.
    assert "pid 5555" in out and "pre-update code" in out
    assert "Planned runtimes the restart phase never touched" in out
    assert "serve [default] pid 5555" in out
    assert "follow-up 'gateway_restart'" in out

    latest = get_hermes_home() / "logs" / "update_receipts" / "latest.json"
    receipt = json.loads(latest.read_text(encoding="utf-8"))
    # (3) was "partial": a success that names the owed restart.
    assert receipt["outcome"] == "success"
    assert [f["step"] for f in receipt["followups"]] == ["gateway_restart"]
    from hermes_cli import update_cmd_fleet
    assert update_cmd_fleet._fleet_restart_obligation_armed()
    # (2) the reconciliation verdict is unchanged.
    by_pid = {o["pid"]: o["outcome"] for o in receipt["runtime_outcomes"]}
    assert by_pid == {4444: "restarted", 5555: "unaccounted"}


def test_clean_update_defers_desktop_owned_serve_and_clears_marker(
    monkeypatch, tmp_path, capsys
):
    """#111494 end to end: the only survivor is the Desktop app's own ``serve``
    backend. The restart phase is forbidden to restart it, so reconciliation must
    not count it as a missed restart either — otherwise every update with the
    Desktop open ends ``partial``/exit 1 and re-arms ``fleet_restart_pending``
    with nothing that could ever discharge it. It is surfaced (``deferred``,
    relaunch hint) rather than dropped."""
    from hermes_cli.update_inventory import (
        RuntimeRecord, UpdatePlan, _restart_mechanism,
    )
    import hermes_cli.update_inventory as ui
    import hermes_cli.process_identity as pi

    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_head_moved_side_effect())

    plan = UpdatePlan()
    plan.runtimes = [
        RuntimeRecord(kind="gateway", profile="default", pid=4444,
                      supervisor="systemd",
                      restart_via=_restart_mechanism("systemd", "default")),
        RuntimeRecord(kind="serve", profile="default", pid=6161,
                      supervisor="desktop",
                      restart_via=_restart_mechanism("desktop", "default"),
                      detail={"create_time": 1000.0}),
    ]
    monkeypatch.setattr(ui, "collect_runtime_inventory", lambda: plan)
    real_match = ui.match_runtime_outcomes

    def _match(p, **kw):
        kw["restarted_services"] = list(kw.get("restarted_services") or []) + [
            "hermes-gateway.service"
        ]
        return real_match(p, **kw)

    monkeypatch.setattr(ui, "match_runtime_outcomes", _match)
    # The gateway leg is healthy on the new code; only the Desktop serve is left.
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **_k: [{"profile": "default", "pid": 4444, "code_sha": POST_SHA,
                       "code_version": "0.21.0", "state": "current"}],
    )
    # Same incarnation still alive: the Desktop serve genuinely survived on pre-update code.
    monkeypatch.setattr(
        pi, "ledger_entries",
        lambda **_k: [{"pid": 6161, "purpose": "serve", "create_time": 1000.0}],
    )

    hermes_main.cmd_update(args)  # no SystemExit(1)

    out = capsys.readouterr().out
    assert "pid 6161" in out and "pre-update code" in out
    assert "relaunch the Desktop app" in out
    assert "Planned runtimes the restart phase never touched" not in out
    assert not update_cmd_fleet._fleet_restart_obligation_armed()

    latest = get_hermes_home() / "logs" / "update_receipts" / "latest.json"
    receipt = json.loads(latest.read_text(encoding="utf-8"))
    assert receipt["outcome"] == "success"
    by_pid = {o["pid"]: o["outcome"] for o in receipt["runtime_outcomes"]}
    assert by_pid == {4444: "restarted", 6161: "deferred"}


def test_interrupt_between_pull_and_restart_leaves_marker(
    monkeypatch, tmp_path
):
    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_head_moved_side_effect())

    def _interrupt(*_a, **_k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(hermes_main, "_clear_bytecode_cache", _interrupt)

    # Was KeyboardInterrupt: Ctrl-C after the commit point exits 130 as an interrupt, not a failure.
    with pytest.raises(SystemExit) as exc:
        hermes_main.cmd_update(args)

    assert exc.value.code == 130
    assert update_cmd_fleet._fleet_restart_obligation_armed()
    record = json.loads(host_obligation.host_obligation_path().read_text(encoding="utf-8"))
    assert record["expected_sha"] == POST_SHA


def test_startup_warn_prints_when_marker_present(capsys):
    update_cmd._write_fleet_restart_pending_marker()
    update_cmd._warn_pending_fleet_restart_on_startup()
    err = capsys.readouterr().err
    assert "did not restart running gateways" in err
    assert "hermes gateway restart" in err


def test_startup_warn_silent_when_nothing_pending(capsys):
    update_cmd._warn_pending_fleet_restart_on_startup()
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


# ── Self-heal: marker left behind by a supervisor-level restart (#105417 / #111272) ──
#
# `systemctl --user restart hermes-gateway` never runs this module's clear path, and an update
# whose fleet probe answered empty exits before clearing — so the marker survives a restart
# that DID bring the fleet to the pulled code, and every later CLI call warns forever. The
# marker is discharged when (and only when) the fleet provably serves expected_sha.


def _patch_marker_sha(monkeypatch, disk_sha):
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: disk_sha)
    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: disk_sha)


def test_startup_warn_discharged_when_fleet_current(monkeypatch, capsys):
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(expected_sha=disk_sha, runtimes=[{"kind": "gateway", "profile": "default"}])
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": disk_sha, "code_version": "0.21.0", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_startup_warn_discharged_when_multiplexer_covers_owed_profiles(monkeypatch, capsys):
    """A current multiplexer discharges every profile named in its live record (#113350)."""
    disk_sha = "e" * 40
    # The marker owns its inventory (two gateways owed); an inventory-less marker
    # discharges on live-fleet evidence alone (#115638).
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": p} for p in ("default", "coder")],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "outcome": "partial",
                "exit_code": 1,
                "plan": {
                    "runtimes": [
                        {"kind": "gateway", "profile": profile, "pid": pid}
                        for profile, pid in (("default", 42), ("coder", 43))
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {
                "profile": "default",
                "pid": 42,
                "code_sha": disk_sha,
                "code_version": "0.21.0",
                "state": "current",
                "served_profiles": ["default", "coder"],
            }
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert not update_cmd_fleet._fleet_restart_obligation_armed()
    # The same live multiplexer coverage also discharges the receipt fallback
    # after an operator has already removed the marker.
    assert update_cmd._pending_fleet_restart_needed() is False


@pytest.mark.parametrize("supervisor", ["desktop", "launchd"])
def test_startup_warn_discharged_when_inventory_holds_supervised_serve(monkeypatch, capsys, supervisor):
    """A supervised serve/dashboard row in the marker's inventory is its supervisor's to
    restart (#115090 for receipts, #111494 for the Desktop backend) — it must not make the
    gateway warning permanently undischargeable once every gateway serves the pulled SHA.

    Only ``desktop`` and ``launchd`` are parametrized: those are the two supervisor values the
    inventory writer can actually put on a serve/dashboard row (``update_inventory``'s ledger
    pass emits exactly launchd, desktop or manual-serve). The systemd/windows-service/service
    members of ``_SUPERVISOR_OWNED_SERVE_BACKENDS`` only ever appear on gateway rows.
    """
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[
            {"kind": "gateway", "profile": "default", "pid": 42, "supervisor": "systemd"},
            {"kind": "serve", "profile": "default", "pid": 6161, "supervisor": supervisor,
             "detail": {"create_time": 1000.0}},
        ],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": disk_sha, "code_version": "0.21.0", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_startup_warn_kept_when_inventory_holds_unclassified_serve(monkeypatch, capsys):
    """Fail-closed stays: a serve row no supervisor owns is still unsettled evidence."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[
            {"kind": "gateway", "profile": "default", "pid": 42, "supervisor": "systemd"},
            {"kind": "serve", "profile": "default", "pid": 6161, "supervisor": "manual"},
        ],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": disk_sha, "code_version": "0.21.0", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert "did not restart running gateways" in capsys.readouterr().err
    assert update_cmd_fleet._fleet_restart_obligation_armed()


@pytest.mark.parametrize(
    "disk_sha, fleet",
    [
        ("e" * 40, [{"profile": "default", "pid": 42, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"}]),
        ("e" * 40, []),  # probe answered empty: no proof either way
        ("e" * 40, [{"profile": "default", "pid": 42, "code_sha": None, "code_version": None, "state": "unknown"}]),
        (None, [{"profile": "default", "code_sha": "e" * 40, "state": "current"}]),
        # checkout moved to a commit unrelated to the marker's SHA: a newer pull owns a fresh obligation
        ("f" * 40, [{"profile": "default", "pid": 42, "code_sha": "e" * 40, "code_version": None, "state": "current"}]),
    ],
    ids=["stale-row", "empty-probe", "unknown-identity", "unknown-checkout", "checkout-moved"],
)
def test_startup_warn_kept_without_positive_evidence(monkeypatch, capsys, disk_sha, fleet):
    update_cmd._write_fleet_restart_pending_marker(expected_sha="e" * 40, runtimes=[{"kind": "gateway", "profile": "default"}])
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **kwargs: fleet)

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert "did not restart running gateways" in capsys.readouterr().err
    assert update_cmd_fleet._fleet_restart_obligation_armed()


# ── Carried local commits: HEAD past ``expected_sha`` with no pull behind it (#119367) ──
#
# A cherry-picked hotfix on top of the pulled SHA moves HEAD without arming a fresh obligation,
# so an equality gate on ``expected_sha`` could never discharge the old one: every CLI start
# warned and every no-op ``hermes update`` exited 1 while the gateway verifiably served HEAD.


def _checkout_with_carried_commit(monkeypatch, tmp_path):
    """A real checkout: the update's SHA plus one local commit on top; returns (expected, head)."""
    import subprocess

    repo = tmp_path / "checkout"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a").write_text("1")
    git("add", "a")
    git("commit", "-qm", "pulled")
    expected = git("rev-parse", "HEAD")
    (repo / "b").write_text("2")
    git("add", "b")
    git("commit", "-qm", "carried hotfix")
    head = git("rev-parse", "HEAD")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    _patch_marker_sha(monkeypatch, head)
    return expected, head


def test_obligation_discharges_when_gateway_serves_descendant_of_expected_sha(monkeypatch, tmp_path, capsys):
    expected, head = _checkout_with_carried_commit(monkeypatch, tmp_path)
    update_cmd._write_fleet_restart_pending_marker(expected_sha=expected, runtimes=[{"kind": "gateway", "profile": "default"}])
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [{"profile": "default", "pid": 42, "code_sha": head, "code_version": "0.21.4", "state": "current"}],
    )
    assert update_cmd._pending_fleet_restart_needed() is False
    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_obligation_kept_when_gateway_serves_stale_code_on_carried_checkout(monkeypatch, tmp_path, capsys):
    expected, _head = _checkout_with_carried_commit(monkeypatch, tmp_path)
    update_cmd._write_fleet_restart_pending_marker(expected_sha=expected, runtimes=[{"kind": "gateway", "profile": "default"}])
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [{"profile": "default", "pid": 42, "code_sha": "0" * 40, "code_version": "0.21.3", "state": "stale"}],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert "did not restart running gateways" in capsys.readouterr().err
    assert update_cmd_fleet._fleet_restart_obligation_armed()


def test_startup_warn_kept_when_receipt_owed_gateway_is_down(monkeypatch, capsys):
    """A sibling the restart phase killed yields no startup row; the marker still owns it."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(expected_sha=disk_sha, runtimes=[{"kind": "gateway", "profile": p} for p in ("alpha", "beta")])
    _patch_marker_sha(monkeypatch, disk_sha)
    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "outcome": "partial",
                "exit_code": 1,
                "plan": {"runtimes": [{"kind": "gateway", "profile": p, "code_sha": "o" * 40, "pid": 1} for p in ("alpha", "beta")]},
                "fleet": [
                    {"profile": "alpha", "pid": 42, "code_sha": disk_sha, "state": "current"},
                    {"profile": "beta", "pid": 43, "code_sha": None, "state": "down"},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "alpha", "pid": 42, "code_sha": disk_sha, "code_version": "0.21.0", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert "did not restart running gateways" in capsys.readouterr().err
    assert update_cmd_fleet._fleet_restart_obligation_armed()


def test_startup_warn_silent_when_failed_receipt_already_restarted_fleet(monkeypatch, capsys):
    """#112604 aftermath: the update pulled ``pulled``, restarted every gateway onto it, then a
    post-restart step crashed (receipt ``failed``, empty ``fleet`` matrix). Later a manual
    ``git pull`` moved the checkout again. The startup hint must not blame that update for a
    restart it performed; ``hermes update``'s catch-up still owes the fleet the checkout."""
    pre, pulled, checkout = "a" * 40, "b" * 40, "c" * 40
    _patch_marker_sha(monkeypatch, checkout)
    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "outcome": "failed", "exit_code": 1,
                "stop_reason": "AttributeError: module 'hermes_cli.main_dashboard' has no attribute 'x'",
                "pre_update": {"sha": pre}, "post_update": {"sha": pulled},
                "gateway_restart": {
                    "restarted_services": ["hermes-gateway"], "relaunched_profiles": [],
                    "externally_supervised_profiles": [], "killed_pids": [], "failed_units": [],
                    "incomplete": False, "phase_error": "",
                },
                "fleet": [],
                "plan": {"runtimes": [{"kind": "gateway", "profile": "default", "code_sha": pre, "pid": 1}]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": pulled, "code_version": "0.21.3", "state": "stale"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert update_cmd_fleet._pending_fleet_restart_needed() is True


def test_startup_warn_silent_when_completed_update_fleet_restarted_onto_moved_checkout(monkeypatch, capsys):
    """The remedy the warning names must clear it: after a completed update, a manual ``git pull``
    plus ``hermes gateway restart`` leaves every owed gateway on today's checkout — newer than the
    update's ``post_update.sha`` — which is nothing that update still owes (#113350 steps 3–4)."""
    pre, pulled, checkout = "a" * 40, "b" * 40, "c" * 40
    _patch_marker_sha(monkeypatch, checkout)
    receipt_dir = get_hermes_home() / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "latest.json").write_text(
        json.dumps(
            {
                "outcome": "success", "exit_code": 0,
                "pre_update": {"sha": pre}, "post_update": {"sha": pulled},
                "gateway_restart": {
                    "restarted_services": ["hermes-gateway"], "relaunched_profiles": [],
                    "externally_supervised_profiles": [], "killed_pids": [], "failed_units": [],
                    "incomplete": False, "phase_error": "",
                },
                "fleet": [{"profile": "default", "pid": 7, "code_sha": pulled, "state": "current"}],
                "plan": {"runtimes": [{"kind": "gateway", "profile": "default", "code_sha": pre, "pid": 1}]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": checkout, "code_version": "0.21.3", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""


# ── Inventory-less markers discharge on live-fleet evidence (#115638) ──
#
# A marker written without an inventory line (legacy markers, or a pull that raced
# a missing pre-update plan) records no owed set, so the inventory check stays
# fail-closed forever and every CLI call warns. With no recorded obligation the
# marker discharges when the live fleet provably serves expected_sha — same
# evidence bar as an inventoried marker, minus the owed-coverage check.


def test_startup_warn_discharged_when_inventory_less_marker_fleet_current(monkeypatch, capsys):
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(expected_sha=disk_sha)
    assert "inventory" not in host_obligation.read_host_obligation()
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": disk_sha, "code_version": "0.21.0", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_startup_warn_kept_when_inventory_less_marker_fleet_stale(monkeypatch, capsys):
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(expected_sha=disk_sha)
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert "did not restart running gateways" in capsys.readouterr().err
    assert update_cmd_fleet._fleet_restart_obligation_armed()

# ── Empty-inventory marker: a pull that recorded no gateway owes nothing (#115311) ──

def _write_marker_with_inventory(expected_sha, runtimes):
    marker = update_cmd_fleet._fleet_restart_pending_marker_path()
    marker.write_text(
        f"started=0\npid=1\nexpected_sha={expected_sha}\n"
        f"inventory={json.dumps({'version': 1, 'runtimes': runtimes})}\n",
        encoding="utf-8",
    )
    return marker


def test_empty_inventory_does_not_arm_marker():
    """A pre-update plan with zero runtimes must never arm the marker: on a no-gateway
    (Desktop-hosted) install every later update would otherwise hit the unbeatable
    'Fleet restart incomplete' exit 1 (#115311)."""
    update_cmd._write_fleet_restart_pending_marker(expected_sha="e" * 40, runtimes=[])
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_pending_fleet_restart_cleared_instead_of_exit_1(monkeypatch, tmp_path):
    """Repro: an already-up-to-date host carrying an empty-inventory marker must exit 0 with
    no restart obligation — not print 'Fleet restart incomplete' and exit 1 (#115311)."""
    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_up_to_date_side_effect())
    marker = _write_marker_with_inventory("abc123", [])

    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: "abc123")

    hermes_main.cmd_update(args)

    assert not marker.exists()


# ── Completion tail guards (#117051 / #95294): a no-op update must not re-kill the fleet ──


def _current_row(sha):
    return [{"profile": "default", "pid": 42, "code_sha": sha, "code_version": "0.21.0", "state": "current"}]


def _plan_with_current_gateway(monkeypatch, sha):
    """Pre-update inventory: one gateway already stamped with the checkout code."""
    import hermes_cli.update_inventory as ui

    plan = ui.UpdatePlan()
    plan.runtimes = [ui.RuntimeRecord(kind="gateway", profile="default", pid=42, supervisor="systemd",
                                      code_sha=sha, restart_via=ui._restart_mechanism("systemd", "default"))]
    monkeypatch.setattr(ui, "collect_runtime_inventory", lambda: plan)


def _spy_fleet_restart(monkeypatch):
    """Record restart-phase entries; the phase itself (drain waits, unit restarts) is not under test."""
    calls = []

    def _spy(plan, gateway_mode):
        calls.append(plan)
        raise SystemExit(3)

    monkeypatch.setattr(update_cmd, "_restart_gateway_fleet_after_update", _spy)
    return calls


def test_up_to_date_update_leaves_current_fleet_alone(monkeypatch, tmp_path, capsys):
    """Every live gateway already serves the checkout code: `hermes update` (cron, a second
    profile) must not drain and restart the shared multiplexer again, and must still discharge
    the obligation it armed and finish clean."""
    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_up_to_date_side_effect("abc123"))
    _patch_marker_sha(monkeypatch, "abc123")
    _plan_with_current_gateway(monkeypatch, "abc123")
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **k: _current_row("abc123"))
    restarts = _spy_fleet_restart(monkeypatch)

    hermes_main.cmd_update(args)

    assert restarts == []
    assert not update_cmd_fleet._fleet_restart_obligation_armed()
    assert "Gateway restart skipped" in capsys.readouterr().out
    from hermes_cli.update_receipt import read_latest_receipt
    receipt = read_latest_receipt()
    assert receipt["outcome"] == "success"
    assert any(skip.get("name") == "gateway_restart" for skip in receipt.get("skips", []))


def test_up_to_date_update_still_restarts_a_stale_gateway(monkeypatch, tmp_path):
    """The guard is evidence-based: one gateway still on pre-update code means the restart runs."""
    args = _update_args()
    _patch_update_deps(monkeypatch, tmp_path, _make_up_to_date_side_effect("abc123"))
    _patch_marker_sha(monkeypatch, "abc123")
    _plan_with_current_gateway(monkeypatch, "abc123")
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **k: _current_row("abc123") + [
            {"profile": "work", "pid": 43, "code_sha": "0" * 40, "code_version": "0.20.0", "state": "stale"}],
    )
    restarts = _spy_fleet_restart(monkeypatch)

    with pytest.raises(SystemExit) as error:
        hermes_main.cmd_update(args)

    assert error.value.code == 3
    assert len(restarts) == 1


def test_second_profile_attaches_to_completed_host_restart(monkeypatch):
    """One host process serves every profile: once its restart is stamped for this checkout,
    another profile's completion skips the restart instead of killing the multiplexer again."""
    _patch_marker_sha(monkeypatch, "abc123")
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **k: [])
    update_cmd._write_fleet_restart_pending_marker(expected_sha="abc123")
    assert update_cmd_fleet._fleet_restart_skip_reason(None) is None

    host_obligation.mark_host_restart_completed("abc123")
    assert update_cmd_fleet._fleet_restart_skip_reason(None)

    # A stamp for other code proves nothing about this checkout.
    host_obligation.mark_host_restart_completed("def456")
    assert update_cmd_fleet._fleet_restart_skip_reason(None) is None


# ── SHA-less inventory-less obligations discharge on live-fleet evidence (#125952) ──
#
# A no-op update whose head capture failed armed the host record with expected_sha=""
# and no inventory. The reader bailed out on the empty SHA before the fleet check, so
# the warning could never clear even with every live gateway current on the checkout.


def test_startup_warn_discharged_when_sha_less_marker_fleet_current(monkeypatch, capsys):
    checkout = "e" * 40
    path = host_obligation.host_obligation_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "version": 1, "started": 0.0, "pid": 424242, "armed_by_profile": "default", "expected_sha": "",
    }), encoding="utf-8")
    _patch_marker_sha(monkeypatch, checkout)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": checkout, "code_version": "0.21.5", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert capsys.readouterr().err == ""
    assert not update_cmd_fleet._fleet_restart_obligation_armed()


def test_startup_warn_kept_when_sha_less_marker_fleet_is_all_external(monkeypatch, capsys):
    """Every live gateway serving ANOTHER checkout root says nothing about this checkout's code:
    the SHA-less marker stays armed exactly as it does with no fleet at all."""
    checkout = "e" * 40
    path = host_obligation.host_obligation_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "version": 1, "started": 0.0, "pid": 424242, "armed_by_profile": "default", "expected_sha": "",
    }), encoding="utf-8")
    _patch_marker_sha(monkeypatch, checkout)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "other", "pid": 43, "code_sha": "f" * 40, "code_version": "0.21.5", "state": "external",
             "code_root": "/elsewhere/hermes-agent"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    assert "did not restart running gateways" in capsys.readouterr().err
    assert update_cmd_fleet._fleet_restart_obligation_armed()


def test_completion_arms_obligation_with_checkout_sha_when_head_capture_empty(monkeypatch):
    """The armer must never record the poisoned shape: an empty head capture falls back to the
    checkout identity the reader compares the fleet against."""
    checkout = "e" * 40
    _patch_marker_sha(monkeypatch, checkout)
    armed = []
    monkeypatch.setattr(update_cmd, "_write_fleet_restart_pending_marker", lambda **kw: armed.append(kw["expected_sha"]))
    monkeypatch.setattr(update_cmd, "run_completion", lambda request: {"exit_code": 0})
    monkeypatch.setattr(update_cmd, "_accept_completion_pm_receipt", lambda *a: None)
    monkeypatch.setattr(update_cmd, "adopt_retired_channel", lambda request: False)

    update_cmd._complete_source_update(
        {"expected_sha": "", "receipt": {"update_id": "u1"}, "windows_resume": None})

    assert armed == [checkout]


# ── #148719 part 2: enrich the startup banner with stale row PID/profile ──
#
# The banner used to repeat "Run `hermes update` or `hermes gateway restart`" forever, even
# after the operator knew a restart was owed. The enhancement names the stale row(s) — the
# profile, its PID, and the exact `hermes gateway restart --profile <name>` that clears that
# one row — while preserving the line log scrapers and part-1 host expectations match on.

def test_startup_warn_names_stale_profile_pid_and_restart_command(monkeypatch, capsys):
    """When the fleet probe finds a stale row, the banner points at it by profile + PID."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "default"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 4242, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    assert "did not restart running gateways" in err
    assert "profile `default`" in err
    assert "PID 4242" in err
    assert "hermes gateway restart --profile default" in err


def test_startup_warn_falls_back_when_stale_row_probe_fails(monkeypatch, capsys):
    """A probe failure still prints the banner; the generic fallback line carries it."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "default"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)

    def _boom(**_kwargs):
        raise RuntimeError("probe down")

    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", _boom)

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    assert "did not restart running gateways" in err
    # No stale row was surfaced, so the generic guidance line still prints.
    assert "Run `hermes update` or `hermes gateway restart`." in err
    # And no per-profile line leaked through.
    assert "--profile" not in err


def test_startup_warn_lists_each_stale_profile_in_a_multiprofile_fleet(monkeypatch, capsys):
    """Two stale profiles -> two per-row lines, each with its own PID and restart command."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[
            {"kind": "gateway", "profile": p} for p in ("default", "coder")
        ],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 4242, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
            {"profile": "coder", "pid": 4343, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "unknown"},
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    assert "profile `default`" in err
    assert "PID 4242" in err
    assert "hermes gateway restart --profile default" in err
    assert "profile `coder`" in err
    assert "PID 4343" in err
    assert "hermes gateway restart --profile coder" in err


def test_startup_warn_does_not_emit_per_profile_line_when_fleet_is_current(monkeypatch, capsys):
    """No stale rows -> no per-profile line. The banner is silent (no warning at all)."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "default"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **kwargs: [
            {"profile": "default", "pid": 42, "code_sha": disk_sha, "code_version": "0.21.0", "state": "current"}
        ],
    )

    update_cmd._warn_pending_fleet_restart_on_startup()

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


# ── #148719 part 2 review: state whitelist + marker-aware owed constraint ──
#
# The first iteration treated every non-current state as a gateway this update owes a
# restart for. That misattributes ``external`` (a separate checkout) and ``restart_pending``
# (a deferred self-restart) — neither is cleared by this update's ``hermes gateway restart``.
# These tests pin the whitelist to {stale, unknown, down} and prove external/restart_pending
# stay invisible while genuine stale rows remain named. The owed-profile constraint now
# reads the marker's own inventory when the host obligation is armed (not an unrelated
# latest.json receipt), keeps a multiplexer serving an owed profile, and fails closed —
# generic fallback only — for an inventory-less/malformed marker so arbitrary fleet rows are
# never attributed to this update.

def _patch_collect_fleet_versions(monkeypatch, rows):
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **_kwargs: rows)


def test_collect_stale_fleet_rows_whitelists_only_stale_unknown_down(monkeypatch):
    """external / restart_pending / current rows are never selected as owed-stale."""
    _patch_collect_fleet_versions(monkeypatch, [
        {"profile": "stale_one", "pid": 11, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "unknown_one", "pid": 12, "code_sha": None, "code_version": None, "state": "unknown"},
        {"profile": "down_one", "pid": 13, "code_sha": None, "code_version": "0.20.0", "state": "down"},
        {"profile": "current_one", "pid": 14, "code_sha": "e" * 40, "code_version": "0.21.0", "state": "current"},
        {"profile": "external_one", "pid": 15, "code_sha": "9" * 40, "code_version": "0.19.0", "state": "external"},
        {"profile": "pending_one", "pid": 16, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "restart_pending"},
    ])
    # Every profile is owed, so the whitelist is the only filter in play.
    owed = {("gateway", p) for p in
            ("stale_one", "unknown_one", "down_one", "current_one", "external_one", "pending_one")}
    rows = update_cmd_fleet._collect_stale_fleet_rows(owed=owed)
    profiles = [row["profile"] for row in rows]
    assert profiles == ["stale_one", "unknown_one", "down_one"]


def test_startup_banner_omits_external_and_restart_pending_rows(monkeypatch, capsys):
    """external and restart_pending rows are not named in the startup banner."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "alpha"}, {"kind": "gateway", "profile": "delta"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    _patch_collect_fleet_versions(monkeypatch, [
        {"profile": "alpha", "pid": 4242, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "beta", "pid": 4243, "code_sha": "9" * 40, "code_version": "0.19.0", "state": "external"},
        {"profile": "gamma", "pid": 4244, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "restart_pending"},
        {"profile": "delta", "pid": 4245, "code_sha": None, "code_version": "0.20.0", "state": "down"},
    ])

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    # Genuine stale/down rows are named with their exact restart command.
    assert "profile `alpha`" in err
    assert "PID 4242 is stale" in err
    assert "profile `delta`" in err
    assert "is down" in err
    # external and restart_pending are never attributed to this update.
    assert "profile `beta`" not in err
    assert "profile `gamma`" not in err
    assert "external" not in err
    assert "restart_pending" not in err


def test_collect_stale_fleet_rows_constrains_to_owed_profiles(monkeypatch):
    """A non-empty owed set hides stale profiles this update does not owe."""
    _patch_collect_fleet_versions(monkeypatch, [
        {"profile": "default", "pid": 1, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "coder", "pid": 2, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "other", "pid": 3, "code_sha": None, "code_version": None, "state": "unknown"},
    ])
    owed = {("gateway", "default")}
    rows = update_cmd_fleet._collect_stale_fleet_rows(owed=owed)
    profiles = [row["profile"] for row in rows]
    assert profiles == ["default"]


def test_collect_stale_fleet_rows_keeps_multiplexer_serving_owed_profile(monkeypatch):
    """A multiplexer row serving an owed profile is kept even if its own profile differs."""
    _patch_collect_fleet_versions(monkeypatch, [
        {
            "profile": "mux", "pid": 99, "code_sha": "7" * 40, "code_version": "0.20.0",
            "state": "stale", "served_profiles": ["default", "coder"],
        },
    ])
    owed = {("gateway", "default")}
    rows = update_cmd_fleet._collect_stale_fleet_rows(owed=owed)
    assert [row["profile"] for row in rows] == ["mux"]


def test_collect_stale_fleet_rows_fails_closed_when_owed_empty_or_none(monkeypatch):
    """An empty/None owed set fails closed: no per-profile rows, generic fallback carries
    the banner. Arbitrary fleet rows are never attributed to this update."""
    _patch_collect_fleet_versions(monkeypatch, [
        {"profile": "default", "pid": 1, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "coder", "pid": 2, "code_sha": None, "code_version": None, "state": "unknown"},
    ])
    assert update_cmd_fleet._collect_stale_fleet_rows(owed=None) == []
    assert update_cmd_fleet._collect_stale_fleet_rows(owed=set()) == []


def test_startup_banner_marker_inventory_constraints_to_owed_profile(monkeypatch, capsys):
    """Marker inventory names one owed profile; an unrelated stale profile is not named."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "default"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    _patch_collect_fleet_versions(monkeypatch, [
        {"profile": "default", "pid": 4242, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "unrelated", "pid": 4243, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
    ])

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    assert "profile `default`" in err
    assert "PID 4242 is stale" in err
    assert "profile `unrelated`" not in err


def test_startup_banner_marker_inventory_keeps_multiplexer_serving_owed(monkeypatch, capsys):
    """A multiplexer serving an owed profile is named even when its own profile differs."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "default"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    _patch_collect_fleet_versions(monkeypatch, [
        {
            "profile": "mux", "pid": 99, "code_sha": "7" * 40, "code_version": "0.20.0",
            "state": "stale", "served_profiles": ["default", "coder"],
        },
    ])

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    assert "profile `mux`" in err
    assert "PID 99 is stale" in err


def test_owed_gateways_for_banner_inventoryless_or_malformed_marker_returns_none(monkeypatch):
    """An inventory-less or malformed marker yields None (fail closed on attribution)."""
    monkeypatch.setattr("hermes_cli.update_cmd_fleet._fleet_restart_obligation_armed", lambda: True)
    # Inventory-less legacy marker: armed, but no inventory field.
    monkeypatch.setattr("hermes_cli.update_cmd_fleet._obligation_fields", lambda: {"expected_sha": "e" * 40})
    assert update_cmd_fleet._owed_gateways_for_banner({}, None) is None
    # Malformed inventory JSON.
    monkeypatch.setattr("hermes_cli.update_cmd_fleet._obligation_fields", lambda: {"inventory": "not-json"})
    assert update_cmd_fleet._owed_gateways_for_banner({}, None) is None
    # Unsupported inventory shape (wrong version).
    monkeypatch.setattr("hermes_cli.update_cmd_fleet._obligation_fields", lambda: {"inventory": '{"version": 2, "runtimes": []}'})
    assert update_cmd_fleet._owed_gateways_for_banner({}, None) is None


def test_startup_banner_inventoryless_marker_falls_back_to_generic(monkeypatch, capsys):
    """An inventory-less marker fails closed: no per-profile attribution, generic fallback."""
    disk_sha = "e" * 40
    update_cmd._write_fleet_restart_pending_marker(
        expected_sha=disk_sha,
        runtimes=[{"kind": "gateway", "profile": "default"}],
    )
    _patch_marker_sha(monkeypatch, disk_sha)
    # Simulate the fail-closed outcome: marker armed but owed unverifiable.
    monkeypatch.setattr("hermes_cli.update_cmd_fleet._owed_gateways_for_banner", lambda r, p: None)
    _patch_collect_fleet_versions(monkeypatch, [
        {"profile": "default", "pid": 4242, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
        {"profile": "other", "pid": 4243, "code_sha": "7" * 40, "code_version": "0.20.0", "state": "stale"},
    ])

    update_cmd._warn_pending_fleet_restart_on_startup()

    err = capsys.readouterr().err
    assert "did not restart running gateways" in err
    assert "Run `hermes update` or `hermes gateway restart`." in err
    assert "profile `default`" not in err
    assert "profile `other`" not in err
