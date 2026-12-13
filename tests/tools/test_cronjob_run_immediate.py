"""Tests for cronjob action='run' immediate execution (#41037).

Before this fix, `cronjob(action='run')` only set next_run_at=now and returned
success, relying on the scheduler ticker to actually run the job. With no
gateway/ticker active (e.g. a CLI-only Windows setup) the job never executed and
last_run_at stayed null forever. Now action='run' claims the job (at-most-once,
blocking a concurrent tick) and fires it inline via the shared run_one_job body.

#76502: the inline fire is synchronous, so while it runs it fires a heartbeat
into the calling agent's activity tracker — otherwise the gateway inactivity
watchdog kills the parent turn at ~1800s.
"""
import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from tools.cronjob_tools import cronjob, _execute_job_now
from terminal_backends.environment import set_activity_callback

_JOB = {"id": "job-run-1", "name": "manual run", "prompt": "hi",
        "schedule": {"kind": "cron", "expr": "0 9 * * *"}}

class TestCronjobRunExecutesImmediately:
    def test_run_action_claims_and_fires_via_run_one_job(self):
        """action='run' must claim the job then fire it through run_one_job."""
        ran = {"job": "after-run", "last_status": "ok", "last_error": None}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed) as m_claim, \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=ran):
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["success"] is True
        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is True
        m_claim.assert_called_once_with("job-run-1", manual=True, return_job=True)
        m_run.assert_called_once_with(claimed, adapters=None, loop=None, extra_prompt=None)

    def test_run_reconciles_external_provider_after_claimed_execution(self):
        """A direct run must re-arm Chronos after it advances next_run_at.

        Otherwise a scheduled Chronos fire that loses its claim to this direct
        run is consumed without a successor one-shot, permanently stalling the
        recurring job.
        """
        order = []
        ran = {"id": "job-run-1", "last_status": "ok", "last_error": None}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job",
                   side_effect=lambda *a, **kw: order.append("run") or True), \
             patch("tools.cronjob_tools.get_job", return_value=ran), \
             patch("tools.cronjob_tools._notify_provider_jobs_changed_safe",
                   side_effect=lambda: order.append("notify")) as m_notify:
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["job"]["executed"] is True
        m_notify.assert_called_once_with()
        # Reconcile only AFTER the run persisted its final state (mark_job_run
        # inside run_one_job), so the provider arms the post-run next_run_at.
        assert order == ["run", "notify"]

    def test_run_reconciles_external_provider_even_when_claimed_run_fails(self):
        """A claimed direct run advances next_run_at at claim time, so the
        provider must be reconciled even when the execution itself fails."""
        failed = {"id": "job-run-1", "last_status": "error", "last_error": "provider 500"}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job", side_effect=RuntimeError("boom")), \
             patch("tools.cronjob_tools.mark_job_run"), \
             patch("tools.cronjob_tools.get_job", return_value=failed), \
             patch("tools.cronjob_tools._notify_provider_jobs_changed_safe") as m_notify:
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is False
        m_notify.assert_called_once_with()

    def test_run_skips_when_claim_lost(self):
        """If the scheduler already holds the fire claim, do NOT double-run."""
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=False), \
             patch("cron.scheduler.run_one_job") as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools._notify_provider_jobs_changed_safe") as m_notify:
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["success"] is True
        assert out["job"]["executed"] is False
        assert out["job"]["execution_success"] is False
        assert "execution_skipped" in out["job"]
        m_run.assert_not_called()  # claim lost -> never fired
        m_notify.assert_not_called()  # the winning scheduler owns the re-arm

    def test_run_reports_failure_from_last_status(self):
        """A failed run is reported via the re-read job's last_status/last_error."""
        failed = {"id": "job-run-1", "last_status": "error", "last_error": "provider 500"}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job", return_value=True), \
             patch("tools.cronjob_tools.get_job", return_value=failed):
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is False
        assert out["job"]["execution_error"] == "provider 500"

    def test_execute_job_now_passes_live_gateway_context_to_delivery(self):
        """Manual runs must deliver on the live gateway adapter's owning loop."""
        adapters = {"matrix": object()}
        gateway_loop = object()
        runner = SimpleNamespace(adapters=adapters, _gateway_loop=gateway_loop)
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        m_run.assert_called_once_with(
            {**_JOB, "fire_claim": {"by": "manual-owner"}},
            adapters=adapters,
            loop=gateway_loop,
            extra_prompt=None,
        )

    def test_execute_job_now_delivers_through_owner_profile_adapters(self):
        """Under multiplex a manual run fired from a secondary profile must deliver through THAT
        profile's adapters, not the default profile's ``runner.adapters`` (wrong Telegram bot)."""
        from pathlib import Path

        default_adapters = {"telegram": object()}
        work_adapters = {"telegram": object()}
        gateway_loop = object()
        runner = SimpleNamespace(
            adapters=default_adapters,
            _gateway_loop=gateway_loop,
            _adapters_for_profile=lambda profile: work_adapters if profile == "work" else default_adapters,
        )
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("hermes_constants.get_hermes_home", return_value=Path("/srv/hermes/profiles/work")), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        assert m_run.call_args.kwargs["adapters"] is work_adapters

    def test_execute_job_now_grants_a_shared_bot_satellite_only_its_routed_targets(self):
        """A credentialless satellite that posts through the primary's bot gets the ticker's
        route-restricted view (``SharedRouteAdapters``), never the whole primary adapter map: an
        unrouted target is a miss (fail closed), the routed one resolves the primary adapter."""
        from pathlib import Path

        from cron.scheduler_preflight import SharedRouteAdapters
        from gateway.profile_routing import ProfileRoute

        primary_bot = object()
        default_adapters = {"telegram": primary_bot}
        runner = SimpleNamespace(
            adapters=default_adapters, _gateway_loop=object(),
            _adapters_for_profile=lambda profile: default_adapters,  # what authz hands a shared-bot satellite
            _is_shared_bot_satellite=lambda profile: profile == "keeper",
        )
        route = ProfileRoute(name="ops", platform="telegram", profile="keeper", chat_id="-100")
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("hermes_constants.get_hermes_home", return_value=Path("/srv/hermes/profiles/keeper")), \
             patch("cron.scheduler_preflight._primary_route_tables_for_current_home", return_value=([route], [route])), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        adapters = m_run.call_args.kwargs["adapters"]
        assert isinstance(adapters, SharedRouteAdapters)
        assert adapters.get("telegram", {"chat_id": "-100"}) is primary_bot
        assert adapters.get("telegram", {"chat_id": "-999"}) is None
        assert adapters.get("telegram") is None

    def test_execute_job_now_lends_routed_platform_to_profile_with_own_bot_on_another_platform(
        self, tmp_path, monkeypatch,
    ):
        """A multiplexed secondary profile that owns a Slack bot still rides the routed primary
        adapter on Discord during manual runs — matching the ticker and ``gateway/cron_fire.py``
        (live reconnects, credential hot-adds, and mid-run drops included)."""
        import hermes_yaml as yaml

        from cron.scheduler_preflight import SharedRouteAdapters
        from gateway.config import Platform

        root = tmp_path / "root"
        sat_home = root / "profiles" / "sat"
        sat_home.mkdir(parents=True)
        (root / "config.yaml").write_text(yaml.safe_dump({
            "gateway": {"multiplex_profiles": True, "profile_routes": [
                {"platform": "discord", "guild_id": "G1", "chat_id": "C1", "profile": "sat"}]},
        }), encoding="utf-8")
        monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)

        primary_discord, own_slack, reconnected_slack, hot_discord = (object() for _ in range(4))
        live_sat = {Platform.SLACK: own_slack}
        owned_sat = {Platform.SLACK}
        runner = SimpleNamespace(
            adapters={Platform.DISCORD: primary_discord},
            _gateway_loop=object(),
            _primary_profile_name="default",
            _profile_adapters={"sat": live_sat},
            _profile_bot_platforms={"sat": owned_sat},
            _adapters_for_profile=lambda profile: live_sat if profile == "sat" else {Platform.DISCORD: primary_discord},
            _is_shared_bot_satellite=lambda profile: False,
        )
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("hermes_constants.get_hermes_home", return_value=sat_home), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        adapters = m_run.call_args.kwargs["adapters"]
        assert isinstance(adapters, SharedRouteAdapters)
        assert adapters.get(Platform.DISCORD, {"chat_id": "C1"}) is primary_discord
        assert adapters.get(Platform.DISCORD, {"chat_id": "unmapped"}) is None
        assert adapters.get(Platform.SLACK, {"chat_id": "S1"}) is own_slack
        assert adapters.get(Platform.SLACK) is own_slack

        # Live reconnect, credential hot-add, and mid-run drop are observed through the view.
        live_sat[Platform.SLACK] = reconnected_slack
        assert adapters.get(Platform.SLACK) is reconnected_slack

        owned_sat.add(Platform.DISCORD)
        live_sat[Platform.DISCORD] = hot_discord
        assert adapters.get(Platform.DISCORD, {"chat_id": "C1"}) is hot_discord

        live_sat.pop(Platform.DISCORD)
        assert adapters.get(Platform.DISCORD, {"chat_id": "C1"}) is None

    def test_execute_job_now_profile_delivery_adapters_boundary_cases(self, tmp_path, monkeypatch):
        """Real-shaped runners (with ``_profile_adapters``) preserve standalone named-profile,
        default-profile, and fail-closed unknown-profile boundaries."""
        import hermes_yaml as yaml

        from gateway.config import Platform

        root = tmp_path / "root"
        work_home = root / "profiles" / "work"
        ghost_home = root / "profiles" / "ghost"
        work_home.mkdir(parents=True)
        ghost_home.mkdir(parents=True)
        (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
        monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)

        primary_adapters = {Platform.DISCORD: object()}
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        # 1) Standalone named profile ("work" is the runner's primary profile).
        standalone_runner = SimpleNamespace(
            adapters=primary_adapters, _gateway_loop=object(),
            _primary_profile_name="work", _profile_adapters={}, _profile_bot_platforms={},
        )
        # 2) Multiplex default profile.
        multiplex_runner = SimpleNamespace(
            adapters=primary_adapters, _gateway_loop=object(),
            _primary_profile_name="default", _profile_adapters={"sat": {Platform.SLACK: object()}},
            _profile_bot_platforms={"sat": {Platform.SLACK}},
        )

        for runner, home, expected in (
            (standalone_runner, work_home, primary_adapters),
            (multiplex_runner, root, primary_adapters),
            (multiplex_runner, ghost_home, {}),
        ):
            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("gateway.run._gateway_runner_ref", return_value=runner), \
                 patch("hermes_constants.get_hermes_home", return_value=home), \
                 patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
                 patch("tools.cronjob_tools.get_job", return_value=completed):
                res = _execute_job_now(dict(_JOB))
            assert res["success"] is True
            got = m_run.call_args.kwargs["adapters"]
            if expected:
                assert got is expected
            else:
                assert got == {} and got is not primary_adapters

    def test_execute_job_now_fails_instead_of_falling_back_when_owner_resolution_raises(self):
        """Fail closed: if the owner profile cannot be resolved, the run is marked failed with the
        error surfaced — it must NOT silently fall back to ``runner.adapters`` (the default bot)."""
        default_adapters = {"telegram": object()}

        def boom(profile):
            raise RuntimeError("profile adapters unavailable")

        runner = SimpleNamespace(adapters=default_adapters, _gateway_loop=object(),
                                 _adapters_for_profile=boom)

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.mark_job_run") as m_mark, \
             patch("tools.cronjob_tools.get_job", return_value=dict(_JOB)):
            res = _execute_job_now(dict(_JOB))

        assert res["claimed"] is True
        assert res["success"] is False
        assert "profile adapters unavailable" in res["error"]
        m_run.assert_not_called()
        m_mark.assert_called_once()
        assert m_mark.call_args.args[1] is False

    def test_execute_job_now_remains_standalone_without_gateway(self):
        """CLI-only runs retain the standalone delivery path."""
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch.dict(sys.modules, {"gateway.run": None}), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        m_run.assert_called_once_with(
            {**_JOB, "fire_claim": {"by": "manual-owner"}},
            adapters=None,
            loop=None,
            extra_prompt=None,
        )

    def test_execute_job_now_marks_failure_on_exception(self):
        """An exception during fire is captured, marked failed, not propagated."""
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job", side_effect=RuntimeError("boom")), \
             patch("tools.cronjob_tools.mark_job_run") as m_mark, \
             patch("tools.cronjob_tools.get_job", return_value=dict(_JOB)):
            res = _execute_job_now(dict(_JOB))
        assert res["claimed"] is True
        assert res["success"] is False
        assert "boom" in res["error"]
        m_mark.assert_called_once_with(
            "job-run-1",
            False,
            "boom",
            expected_fire_owner="manual-owner",
        )

    def test_execute_job_now_heartbeats_while_job_runs(self):
        """A manual run ticks the caller's activity tracker while the job
        executes so the gateway inactivity watchdog doesn't kill the parent
        turn (#76502)."""
        touches = []
        heartbeat_seen = threading.Event()

        def record(desc):
            touches.append(desc)
            heartbeat_seen.set()

        set_activity_callback(record)
        try:
            def slow_run(job, **kw):
                # Deterministic: block until at least one heartbeat has fired
                # (bounded so a broken heartbeat can't hang the test).
                assert heartbeat_seen.wait(timeout=5.0), "no heartbeat within 5s"
                return True

            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_INTERVAL", 0.05), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run) as m_run, \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _execute_job_now(dict(_JOB))

            m_run.assert_called_once()
            assert res["success"] is True, res
            assert touches
        finally:
            set_activity_callback(None)

    def test_heartbeat_stops_at_ceiling_but_job_completes(self):
        """Past _CRON_RUN_HEARTBEAT_CEILING the heartbeat stops (so the
        gateway watchdog regains authority over a wedged run) while the job
        itself keeps running to completion."""
        touches = []
        first_beat = threading.Event()

        def record(desc):
            touches.append(desc)
            first_beat.set()

        set_activity_callback(record)
        try:
            def slow_run(job, **kw):
                # Ceiling=0 → the very first wake stops the loop without
                # touching. Give it a couple of cycles to prove silence.
                time.sleep(0.2)
                return True

            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_INTERVAL", 0.05), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_CEILING", 0.0), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _execute_job_now(dict(_JOB))
            assert res["success"] is True, res
            assert not first_beat.is_set(), touches   # heartbeat never fired
        finally:
            set_activity_callback(None)

    def test_heartbeat_survives_callback_exception(self):
        """One raising callback must not silently kill watchdog protection
        for the rest of a long job — the loop continues heartbeating."""
        calls = []
        second_beat = threading.Event()

        def flaky(desc):
            calls.append(desc)
            if len(calls) >= 2:
                second_beat.set()
            if len(calls) == 1:
                raise RuntimeError("transient")

        set_activity_callback(flaky)
        try:
            def slow_run(job, **kw):
                # Block until a heartbeat AFTER the raising one has fired.
                assert second_beat.wait(timeout=5.0), \
                    "heartbeat stopped after one callback exception"
                return True

            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_INTERVAL", 0.05), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _execute_job_now(dict(_JOB))
            assert res["success"] is True, res
            assert len(calls) >= 2, calls
        finally:
            set_activity_callback(None)

class TestManualRunReportsDeliveryFailure:
    """#83993: a manual run whose agent succeeded but whose delivery failed
    must not come back as success=True with no error — the calling agent
    relays that result to the user."""

    def test_delivery_failed_status_is_not_success_and_surfaces_reason(self):
        refreshed = {
            "id": "job-run-1",
            "last_status": "delivery_failed",
            "last_error": None,
            "last_delivery_error": "live adapter send failed: 502 (target telegram:123)",
        }
        with patch("tools.cronjob_tools.claim_job_for_fire",
                   return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("cron.scheduler.run_one_job", return_value=True), \
             patch("tools.cronjob_tools.get_job", return_value=refreshed):
            res = _execute_job_now(dict(_JOB))

        assert res["claimed"] is True
        assert res["success"] is False
        assert "502" in res["error"]


def test_cronjob_helpers_populate_lazy_imports_when_called_directly():
    import tools.cronjob_tools as ct

    saved = {k: ct.__dict__.pop(k) for k in ct._CRON_LAZY_KEYS if k in ct.__dict__}
    try:
        completion = ct._manual_run_completion({"success": True}, "missing-id", "nightly", "local", 0.0)
        assert completion["status"] == "completed"
        ct.__dict__.pop("claim_job_for_fire", None)
        ct.__dict__.pop("get_job", None)
        claimed, err = ct._claim_for_manual_run("missing-id", "test")
        assert claimed is None and err is not None
        assert "NameError" not in (err.get("error") or "")
        assert err["claimed"] is False
    finally:
        for k, v in saved.items():
            ct.__dict__.setdefault(k, v)
