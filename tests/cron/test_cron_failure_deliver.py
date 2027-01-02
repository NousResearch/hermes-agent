"""Per-job ``failure_deliver`` routing (NS-788).

A job's FAILURE notices (run failed, escaped scheduler exception, blocked-config
alerts) resolve their delivery targets from ``failure_deliver``
when the job sets it, falling back to ``deliver`` when unset — so existing
jobs behave byte-identically. ``failure_deliver: local`` is structural silence
for failures: nothing is sent, but state (last_status, run history, output
file) is still recorded. Success-path delivery never reads ``failure_deliver``.

The grammar is exactly the ``deliver`` grammar — same normalization, same
validation — reused, not duplicated.
"""

import json

import pytest

import cron.scheduler as s
from cron import scheduler_delivery as sched_delivery
from cron import scheduler_preflight as sched_preflight
from cron.scheduler import _resolve_delivery_targets


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    """Isolated cron environment with temp HERMES_HOME."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "cron").mkdir()
    (hermes_home / "cron" / "output").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    import cron.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")

    return hermes_home


@pytest.fixture
def run_env(monkeypatch, tmp_path):
    """Drive run_one_job with the REAL delivery path down to a fake sender.

    Bookkeeping primitives are recorded; durable enqueue, gateway drain and
    target resolution are real. Only the outbound platform sender is replaced.
    Queued runs drain explicitly; direct script runs must deliver without a gateway.
    """
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    send_calls = []
    transport = {"success": True}

    async def fake_sender(pconfig, chat_id, message, *, thread_id=None,
                          media_files=None, force_document=False, caption=None):
        send_calls.append({"chat_id": chat_id, "message": message})
        success = transport.get("alerts_success", transport["success"]) if chat_id == "alerts" else transport["success"]
        return {"success": success, "chat_id": chat_id,
                "message_id": "1.2", "error": None if success else "transport refused"}

    import gateway.platform_registry as reg
    import hermes_cli.plugins as hp

    entry = reg.platform_registry.get("slack")
    if entry is None:
        hp.discover_plugins()
        entry = reg.platform_registry.get("slack")
    if entry is None:
        pytest.skip("slack platform entry not registered")
    monkeypatch.setattr(entry, "standalone_sender_fn", fake_sender)
    monkeypatch.setattr(hp, "discover_plugins", lambda *a, **k: None)

    state: dict = {"send": send_calls, "marked": [], "saved": [], "finished": []}
    from cron import delivery_queue
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", home / "cron" / "deliveries.db")

    def drain(*, for_failure):
        assert send_calls == [], "delivery must wait for the gateway drain"
        pending = delivery_queue.get_status("exec-t")
        assert pending is not None and pending["status"] == "pending"
        assert bool(pending["for_failure"]) is for_failure
        assert s.drain_delivery_queue(adapters={}, loop=None) == 1
        result = delivery_queue.get_status("exec-t")
        assert result is not None
        assert result["status"] == ("delivered" if transport["success"] else "failed")
        assert s.drain_delivery_queue(adapters={}, loop=None) == 0

    state["drain"] = drain
    state["transport"] = transport

    monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": "exec-t"})
    monkeypatch.setattr(s, "claim_dispatch", lambda _job_id: True)
    monkeypatch.setattr(s, "mark_execution_running", lambda _execution_id: {})
    monkeypatch.setattr(
        s, "save_job_output",
        lambda jid, out: state["saved"].append(jid) or f"/tmp/{jid}.txt",
    )
    monkeypatch.setattr(
        s, "mark_job_run",
        lambda *a, **kw: state["marked"].append((a, kw)) or True,
    )
    monkeypatch.setattr(
        s, "finish_execution",
        lambda *a, **kw: state["finished"].append((a, kw)),
    )
    # The drain settles a queued outcome in the (stubbed) ledger: record it the same way.
    from cron import executions
    monkeypatch.setattr(
        executions, "settle_delivery_outcome",
        lambda execution_id, outcome: state["finished"].append(
            ((execution_id,), {"delivery_outcome": outcome})) or True,
    )
    # No durable incident store in play: never acked, no id.
    monkeypatch.setattr(
        s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, None)
    )
    monkeypatch.setattr(s, "load_config", dict)
    return state


def _failing_run_job(error="provider exploded"):
    def _fake(job, **_kw):
        return (False, "raw output", "", error)
    return _fake


def _succeeding_run_job(final="all good, here is the brief"):
    def _fake(job, **_kw):
        return (True, "raw output", final, None)
    return _fake


class TestFailureDeliverRouting:
    def test_failure_without_failure_deliver_goes_to_deliver_targets(
        self, run_env, monkeypatch
    ):
        """(a) Unset failure_deliver = today's behavior: failure summary to
        the job's deliver targets."""
        monkeypatch.setattr(s, "run_job", _failing_run_job())

        s.run_one_job({"id": "j1", "name": "scout", "deliver": "slack:D0MAIN"})

        run_env["drain"](for_failure=True)
        assert [c["chat_id"] for c in run_env["send"]] == ["D0MAIN"]
        assert "failed" in run_env["send"][0]["message"].lower()

    def test_failure_deliver_local_is_silent_but_state_is_recorded(
        self, run_env, monkeypatch
    ):
        """(b) failure_deliver: local — no delivery leaves the process, but
        the run is still saved and marked failed."""
        monkeypatch.setattr(s, "run_job", _failing_run_job())

        s.run_one_job({
            "id": "j2", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "local",
        })

        assert run_env["send"] == []
        # State recording is untouched by the silence.
        assert run_env["saved"] == ["j2"]
        assert len(run_env["marked"]) == 1
        args, _kw = run_env["marked"][0]
        assert args[0] == "j2" and args[1] is False
        assert "provider exploded" in args[2]

    def test_failure_deliver_explicit_target_wins_over_deliver(
        self, run_env, monkeypatch
    ):
        """(c) failure_deliver set to a different target: the failure notice
        goes THERE, and nothing goes to the deliver target."""
        monkeypatch.setattr(s, "run_job", _failing_run_job())

        s.run_one_job({
            "id": "j3", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "slack:D0ALERTS",
        })

        run_env["drain"](for_failure=True)
        assert [c["chat_id"] for c in run_env["send"]] == ["D0ALERTS"]
        assert "failed" in run_env["send"][0]["message"].lower()

    def test_success_ignores_failure_deliver(self, run_env, monkeypatch):
        """(d) Success output still goes to deliver — failure_deliver is
        never consulted on the success path."""
        monkeypatch.setattr(s, "run_job", _succeeding_run_job())

        ok = s.run_one_job({
            "id": "j4", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "slack:D0ALERTS",
        })

        assert ok is True
        run_env["drain"](for_failure=False)
        assert [c["chat_id"] for c in run_env["send"]] == ["D0MAIN"]
        assert "all good, here is the brief" in run_env["send"][0]["message"]


class TestEscapedExceptionPath:
    """The scheduler-layer exception handler is the second failure-delivery
    site — it must honor failure_deliver identically."""

    def _raise_run_job(self, monkeypatch):
        monkeypatch.setattr(
            s, "run_job",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("cannot import name X")
            ),
        )

    def test_escaped_failure_honors_failure_deliver_target(
        self, run_env, monkeypatch
    ):
        self._raise_run_job(monkeypatch)

        ok = s.run_one_job({
            "id": "j5", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "slack:D0ALERTS",
        })

        assert ok is False
        assert [c["chat_id"] for c in run_env["send"]] == ["D0ALERTS"]

    def test_escaped_failure_with_failure_deliver_local_is_silent(
        self, run_env, monkeypatch
    ):
        self._raise_run_job(monkeypatch)

        ok = s.run_one_job({
            "id": "j6", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "local",
        })

        assert ok is False
        assert run_env["send"] == []
        # Failure is still recorded.
        assert len(run_env["marked"]) == 1
        args, _kw = run_env["marked"][0]
        assert args[1] is False and "cannot import name X" in args[2]


class TestResolutionGrammar:
    """(e) failure_deliver shares deliver's exact value grammar — the same
    normalization/expansion path, not a parallel one."""

    def test_comma_list_and_thread_grammar(self):
        """The comma-combine + platform:chat:thread forms deliver's grammar
        supports work identically for failure_deliver."""
        job = {
            "deliver": "local",
            "failure_deliver": "slack:D0ALERTS,telegram:-1001:17",
        }
        targets = _resolve_delivery_targets(job, for_failure=True)
        assert [(t["platform"], t["chat_id"], t.get("thread_id")) for t in targets] == [
            ("slack", "D0ALERTS", None),
            ("telegram", "-1001", "17"),
        ]

    def test_legacy_list_value_is_flattened_like_deliver(self):
        """Same list/tuple tolerance _normalize_deliver_value grants deliver."""
        job = {"deliver": "local", "failure_deliver": ["slack:D0ALERTS"]}
        targets = _resolve_delivery_targets(job, for_failure=True)
        assert [(t["platform"], t["chat_id"]) for t in targets] == [
            ("slack", "D0ALERTS")
        ]


class TestToolSurface:
    """cronjob(action=create/update) accepts failure_deliver with deliver's
    validation — reusing the same normalize/validate helpers."""

    def test_create_stores_failure_deliver(self, cron_env):
        from tools.cronjob_tools import cronjob
        from cron.jobs import get_job

        result = json.loads(cronjob(
            action="create",
            prompt="scan",
            schedule="every 1h",
            deliver="slack:D0MAIN",
            failure_deliver="local",
        ))
        assert result["success"] is True
        assert get_job(result["job_id"])["failure_deliver"] == "local"

    def test_create_without_failure_deliver_does_not_persist_the_key(self, cron_env):
        """Existing-job byte-identity: the field only exists when set."""
        from tools.cronjob_tools import cronjob
        from cron.jobs import get_job

        result = json.loads(cronjob(
            action="create", prompt="scan", schedule="every 1h",
        ))
        assert result["success"] is True
        assert "failure_deliver" not in get_job(result["job_id"])

    def test_create_flattens_list_value_like_deliver(self, cron_env):
        from tools.cronjob_tools import cronjob
        from cron.jobs import get_job

        result = json.loads(cronjob(
            action="create",
            prompt="scan",
            schedule="every 1h",
            failure_deliver=["slack", "telegram"],
        ))
        assert result["success"] is True
        assert get_job(result["job_id"])["failure_deliver"] == "slack,telegram"

    def test_create_rejects_bad_bot_chat_profile_same_as_deliver(self, cron_env):
        from tools.cronjob_tools import cronjob

        via_failure = json.loads(cronjob(
            action="create", prompt="scan", schedule="every 1h",
            failure_deliver="bot-chat:no-such-profile-xyz",
        ))
        via_deliver = json.loads(cronjob(
            action="create", prompt="scan", schedule="every 1h",
            deliver="bot-chat:no-such-profile-xyz",
        ))
        assert via_failure["success"] is False
        assert via_deliver["success"] is False
        # Same validator, same message.
        assert via_failure["error"] == via_deliver["error"]

    def test_update_sets_and_clears_failure_deliver(self, cron_env):
        from cron.jobs import create_job, get_job
        from tools.cronjob_tools import cronjob

        job = create_job(prompt="scan", schedule="every 1h")
        result = json.loads(cronjob(
            action="update", job_id=job["id"], failure_deliver="slack:D0ALERTS",
        ))
        assert result["success"] is True
        assert get_job(job["id"])["failure_deliver"] == "slack:D0ALERTS"

        # '' clears — job falls back to deliver on failures again.
        result = json.loads(cronjob(
            action="update", job_id=job["id"], failure_deliver="",
        ))
        assert result["success"] is True
        assert not get_job(job["id"]).get("failure_deliver")


class TestOutcomeBookkeeping:
    """Review finding B1 (NS-788): delivery bookkeeping — outcome
    classification, unresolved-origin, incident 'alerted' marking — must
    read the SAME lane the notice was actually routed through, or the
    execution history and incident store record lies (silenced failures
    logged 'delivered'; delivered failures logged 'not_configured')."""

    @staticmethod
    def _outcome(state):
        assert state["finished"], "finish_execution never called"
        _a, kw = state["finished"][-1]
        return kw.get("delivery_outcome")

    def test_fd_local_failure_records_suppressed_not_delivered(
        self, run_env, monkeypatch
    ):
        alerted = []
        monkeypatch.setattr(s, "_mark_incident_alerted", alerted.append)
        monkeypatch.setattr(
            s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, "inc-local")
        )
        monkeypatch.setattr(s, "run_job", _failing_run_job())

        s.run_one_job({
            "id": "b1a", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "local",
        })

        assert run_env["send"] == []
        assert self._outcome(run_env) == "suppressed"
        assert s.drain_delivery_queue(adapters={}, loop=None) == 0
        assert alerted == [], "silenced failure must NOT mark incident alerted"

    @pytest.mark.parametrize("transport_success", [True, False])
    def test_fd_explicit_target_failure_records_delivered(
        self, run_env, monkeypatch, transport_success
    ):
        """deliver=origin (unresolvable) + failure_deliver=explicit target:
        the notice is queued then delivered, never 'not_configured'."""
        alerted = []
        monkeypatch.setattr(s, "_mark_incident_alerted", lambda incident_id, execution_id=None: alerted.append(incident_id))
        monkeypatch.setattr(
            s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, "inc-b1")
        )
        monkeypatch.setattr(s, "run_job", _failing_run_job())

        s.run_one_job({
            "id": "b1b", "name": "scout",
            "deliver": "origin", "failure_deliver": "slack:D0OPS",
        })

        run_env["transport"]["success"] = transport_success
        assert self._outcome(run_env) == "queued"
        assert alerted == [], "admission alone must NOT mark incident alerted"
        run_env["drain"](for_failure=True)
        assert [c["chat_id"] for c in run_env["send"]] == ["D0OPS"]
        assert "failed" in run_env["send"][0]["message"].lower()
        assert self._outcome(run_env) == ("delivered" if transport_success else "failed")
        assert alerted == (["inc-b1"] if transport_success else []), (
            "only a delivered failure ping may mark the incident alerted"
        )

    def test_success_outcome_still_reads_deliver_lane(self, run_env, monkeypatch):
        """Success bookkeeping is untouched: fd set, success delivers to
        deliver and records queue admission before the actual send."""
        monkeypatch.setattr(s, "run_job", _succeeding_run_job())

        s.run_one_job({
            "id": "b1c", "name": "scout",
            "deliver": "slack:D0MAIN", "failure_deliver": "local",
        })

        assert self._outcome(run_env) == "queued"
        run_env["drain"](for_failure=False)
        assert [c["chat_id"] for c in run_env["send"]] == ["D0MAIN"]
        assert self._outcome(run_env) == "delivered"


class TestPreflightAndDashboardLanes:
    """Follow-up (salvage): the failure lane is validated everywhere the
    deliver lane is — preflight config checks and the dashboard update
    normalizer — so a typo'd failure target is caught before a failure
    needs it."""

    def test_preflight_blocks_unknown_failure_platform(self, monkeypatch):
        """A bogus failure_deliver platform blocks at preflight, exactly
        like a bogus deliver platform would."""
        monkeypatch.setattr(sched_delivery, "_is_known_delivery_platform", lambda _p: False)
        err = sched_preflight._preflight_check_delivery({
            "id": "p1", "deliver": "local",
            "failure_deliver": "nonexistent-platform:C1",
        })
        assert err is not None and "not a known" in err

    def test_preflight_failure_deliver_local_adds_no_platforms(self):
        """failure_deliver: local adds nothing to check — a deliver=local
        job with suppressed failures stays zero-cost at preflight."""
        assert sched_preflight._preflight_check_delivery({
            "id": "p2", "deliver": "local", "failure_deliver": "local",
        }) is None

    def test_preflight_duplicate_lane_not_checked_twice(self, monkeypatch):
        """failure_deliver equal to deliver must not double-check (or
        double-report) the same platform."""
        seen = []

        def _known(p):
            seen.append(p)
            return False

        monkeypatch.setattr(sched_delivery, "_is_known_delivery_platform", _known)
        sched_preflight._preflight_check_delivery({
            "id": "p3", "deliver": "ghost:C1", "failure_deliver": "ghost:C1",
        })
        assert seen == ["ghost"]

    def test_dashboard_update_normalizes_failure_deliver(self, tmp_path):
        """The dashboard update lane normalizes failure_deliver like
        deliver: text stripped, empty clears (None) instead of
        coalescing to a target."""
        from hermes_cli.web_routers.cron import _normalize_dashboard_cron_updates

        out = _normalize_dashboard_cron_updates(
            {"failure_deliver": "  slack:D0ALERTS  "}, tmp_path
        )
        assert out["failure_deliver"] == "slack:D0ALERTS"

        cleared = _normalize_dashboard_cron_updates(
            {"failure_deliver": ""}, tmp_path
        )
        assert cleared["failure_deliver"] is None


def _drain_failed_delivery(mode, monkeypatch):
    from cron import delivery_queue

    if mode == "abandoned":
        assert delivery_queue.claim_next() is not None
        # Model a replacement gateway observing a dead delivery owner.
        monkeypatch.setattr(delivery_queue, "_PROCESS_ID", "replacement-gateway")
        monkeypatch.setattr(delivery_queue, "_owner_is_live", lambda *_: False)
    s.drain_delivery_queue(adapters={}, loop=None)


@pytest.mark.parametrize("mode", ["direct", "queued", "abandoned"])
@pytest.mark.parametrize("notice_success", [True, False])
def test_output_delivery_failure_notifies_once_without_recursing(run_env, monkeypatch, mode, notice_success):
    from cron import delivery_queue

    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=notice_success)
    s.run_one_job({
        "id": "delivery-failure", "name": "report",
        "deliver": "slack:report", "failure_deliver": "slack:alerts",
        "no_agent": mode == "direct",
    })
    if mode != "direct":
        _drain_failed_delivery(mode, monkeypatch)
    primary = [] if mode == "abandoned" else ["report"]
    assert [call["chat_id"] for call in run_env["send"]] == primary + ["alerts"]
    notice = run_env["send"][-1]["message"]
    assert ("unknown" if mode == "abandoned" else "transport refused") in notice
    # A send whose owner died mid-send may have arrived: never claim it failed.
    assert ("may not have been delivered" if mode == "abandoned"
            else "delivering its result failed") in notice
    assert delivery_queue.get_status("exec-t:delivery-failure")["status"] == (
        "delivered" if notice_success else "failed")
    assert s.drain_delivery_queue(adapters={}, loop=None) == 0


@pytest.mark.parametrize("mode", ["direct", "queued", "abandoned"])
def test_failed_run_notice_delivery_does_not_create_another_notice(run_env, monkeypatch, mode):
    from cron import delivery_queue

    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(s, "run_job", _failing_run_job())
    run_env["transport"]["success"] = False
    s.run_one_job({
        "id": "failed-run", "name": "report",
        "deliver": "slack:report", "failure_deliver": "slack:alerts",
        "no_agent": mode == "direct",
    })
    if mode != "direct":
        _drain_failed_delivery(mode, monkeypatch)
    assert [call["chat_id"] for call in run_env["send"]] == ([] if mode == "abandoned" else ["alerts"])
    assert delivery_queue.get_status("exec-t:delivery-failure") is None
    assert s.drain_delivery_queue(adapters={}, loop=None) == 0


def test_refusing_lane_notifies_once_per_incident_not_once_per_run(run_env, monkeypatch):
    """A lane that refuses every run raises ONE notice; a clean send resolves it, so the next
    refusal is news again (cron/incidents.py throttle, #158538)."""
    from cron import delivery_queue

    ids = iter(f"exec-{n}" for n in range(10))
    monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": next(ids)})
    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    job = {"id": "refused-lane", "name": "report", "deliver": "slack:report",
           "failure_deliver": "slack:alerts", "no_agent": True}

    def notices():
        return [call for call in run_env["send"] if call["chat_id"] == "alerts"]

    run_env["transport"].update(success=False, alerts_success=True)
    s.run_one_job(dict(job))
    s.run_one_job(dict(job))
    assert len(notices()) == 1, "the second refusal inside the cooldown must not notify again"
    assert "delivering its result failed" in notices()[0]["message"]

    run_env["transport"]["success"] = True
    s.run_one_job(dict(job))
    run_env["transport"]["success"] = False
    s.run_one_job(dict(job))
    assert len(notices()) == 2


@pytest.mark.parametrize("home", ["alerts", "report"])
def test_refused_output_without_failure_lane_notifies_a_different_home_channel(
        run_env, monkeypatch, home):
    """No ``failure_deliver``: the notice goes to the platform's home channel only when that is a
    different destination. The refused target is never sent to twice."""
    monkeypatch.setenv("SLACK_HOME_CHANNEL", home)
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)

    s.run_one_job({"id": "no-lane", "name": "report", "deliver": "slack:report", "no_agent": True})

    sends = [call["chat_id"] for call in run_env["send"]]
    assert sends.count("report") == 1, "the refused target must not get a second send"
    assert sends.count("alerts") == (1 if home == "alerts" else 0)


def test_gateway_hosted_script_job_leaves_its_notice_to_the_live_drain(run_env, monkeypatch):
    """A no_agent refusal inside the gateway (live adapters) queues its notice instead of sending
    it through the standalone lane, so the drain delivers it with the live adapters."""
    from cron import delivery_queue

    class LiveAdapters(dict):
        pass

    live = LiveAdapters()
    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)
    s.run_one_job({"id": "gw-script", "name": "report", "deliver": "slack:report",
                   "failure_deliver": "slack:alerts", "no_agent": True}, adapters=live, loop=None)

    assert [call["chat_id"] for call in run_env["send"]] == ["report"]
    assert delivery_queue.get_status("exec-t:delivery-failure")["status"] == "pending"

    real_deliver = s._deliver_result
    seen_adapters = []

    def spy(job, content, **kw):
        seen_adapters.append(kw.get("adapters"))
        return real_deliver(job, content, **kw)

    monkeypatch.setattr(s, "_deliver_result", spy)
    assert s.drain_delivery_queue(adapters=live, loop=None) == 1
    assert seen_adapters == [live]
    assert [call["chat_id"] for call in run_env["send"]] == ["report", "alerts"]
    assert delivery_queue.get_status("exec-t:delivery-failure")["status"] == "delivered"


def test_refusal_seen_before_any_lane_notifies_once_a_lane_exists(run_env, monkeypatch):
    """A refusal with nowhere to send a notice leaves the incident un-notified; once a lane is
    configured, the next refusal notifies, and the throttle still holds after that."""
    from cron import delivery_queue

    ids = iter(f"exec-{n}" for n in range(10))
    monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": next(ids)})
    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)
    job = {"id": "late-lane", "name": "report", "deliver": "slack:report", "no_agent": True}

    s.run_one_job(dict(job))
    job["failure_deliver"] = "slack:alerts"
    s.run_one_job(dict(job))
    s.run_one_job(dict(job))

    sends = [call["chat_id"] for call in run_env["send"]]
    assert sends.count("report") == 3 and sends.count("alerts") == 1


def test_external_worker_script_job_leaves_its_notice_to_the_gateway(run_env, monkeypatch):
    """A managed external worker has no adapters either, but its notice must wait for the
    gateway drain (the only lane to relay-fronted platforms), not go out standalone."""
    from cron import delivery_queue

    monkeypatch.setenv("_HERMES_CRON_EXTERNAL_WORKER", "outer-exec")
    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)
    s.run_one_job({"id": "worker-script", "name": "report", "deliver": "slack:report",
                   "failure_deliver": "slack:alerts", "no_agent": True})

    assert [call["chat_id"] for call in run_env["send"]] == ["report"]
    assert delivery_queue.get_status("exec-t:delivery-failure")["status"] == "pending"


@pytest.mark.parametrize("failure_deliver", ["slack:report", "slack:report,slack:alerts"])
def test_failure_lane_naming_the_refused_target_never_resends_to_it(
        run_env, monkeypatch, failure_deliver):
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)

    s.run_one_job({"id": "same-lane", "name": "report", "deliver": "slack:report",
                   "failure_deliver": failure_deliver, "no_agent": True})

    sends = [call["chat_id"] for call in run_env["send"]]
    assert sends.count("report") == 1
    assert sends.count("alerts") == ("alerts" in failure_deliver)


def test_failure_lane_all_skips_only_the_home_that_refused(run_env, monkeypatch):
    """``failure_deliver: all`` expands per home: the home that refused is dropped, the others
    still get the notice."""
    from cron import scheduler_delivery

    monkeypatch.setattr(scheduler_delivery, "_expand_routing_tokens",
                        lambda part: ["slack:report", "slack:alerts"] if part == "all" else [part])
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)
    real_deliver = s._deliver_result
    notice_jobs = []

    def spy(job, content, **kw):
        if kw.get("for_failure"):
            notice_jobs.append(dict(job))
        return real_deliver(job, content, **kw)

    monkeypatch.setattr(s, "_deliver_result", spy)
    s.run_one_job({"id": "all-lane", "name": "report", "deliver": "slack:report",
                   "failure_deliver": "all", "no_agent": True})

    sends = [call["chat_id"] for call in run_env["send"]]
    assert sends.count("report") == 1 and sends.count("alerts") == 1
    # The expansion gains no mirror eligibility the broadcast token did not have.
    assert [job.get("attach_to_session") for job in notice_jobs] == [False]


def test_filtered_explicit_failure_lane_keeps_its_mirror_setting(run_env, monkeypatch):
    """Dropping a refused explicit target is not a broadcast: the remaining explicit target keeps
    the job's own attach_to_session."""
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())
    run_env["transport"].update(success=False, alerts_success=True)
    real_deliver = s._deliver_result
    notice_jobs = []

    def spy(job, content, **kw):
        if kw.get("for_failure"):
            notice_jobs.append(dict(job))
        return real_deliver(job, content, **kw)

    monkeypatch.setattr(s, "_deliver_result", spy)
    s.run_one_job({"id": "kept-mirror", "name": "report", "deliver": "slack:report",
                   "failure_deliver": "slack:report,slack:alerts", "attach_to_session": True,
                   "no_agent": True})

    assert [(job["failure_deliver"], job.get("attach_to_session")) for job in notice_jobs] == [
        ("slack:alerts", True)]


# The run_env fixture stubs the incident gate per-test; the Bot Chat repeat-gate tests below
# need the REAL incident store (real signature dedup, real alerted_at stamping) under the tmp
# home — that store is exactly what the withheld-repeat decision reads.
_REAL_UPSERT_INCIDENT_FOR_FAILURE = s._upsert_incident_for_failure


class TestBotChatQueuedRepeatGate:
    """t_0ae4b6db: a no-agent job's failure notice sent to the Bot Chat lane books the ledger
    ``queued`` — a durable receipt at the target profile's authority, or a parked record
    awaiting a later tick — and no drain lane ever revisits these sends (the queue-drain
    marking covers only rows queued through ``cron.delivery_queue``, which no-agent jobs do
    not use). The durable queueing is the alert: without marking the incident there, the
    ``cron.failure_repeat_alert_hours`` gate never engages and a frequently failing job floods
    its owner's chat every run. Fail → fail → succeed → fail must notice runs 1 and 4 only.
    The queue-drain lane keeps the opposite contract (admission alone must NOT mark — see
    TestOutcomeBookkeeping): a queue row can still be fenced, retried or dropped by a
    replacement gateway; a committed Bot Chat receipt or parked record can't be silently lost
    by anyone but the target itself."""

    @staticmethod
    def _gate_env(run_env, monkeypatch):
        """Real incident store + a Bot Chat door that commits every notice as a durable
        ``queued`` receipt (the real live-owner outcome), counting the notices admitted."""
        from bots import live_delivery as mailbox

        notices = []

        def door(home, owner, message, *, delivery_id, presentation="notice",
                 notification_category="result", **_kw):
            notices.append({"message": message, "category": notification_category})
            return {"status": "queued", "message": message,
                    "admission_id": f"adm-{delivery_id[:8]}",
                    "notification_category": notification_category}

        monkeypatch.setattr(mailbox, "find_canonical_live_owner",
                            lambda home: {"profile_home": str(home), "session_id": "local-bot",
                                          "canonical": True, "lease_id": "auth-1",
                                          "live_session_id": "local-bot"})
        monkeypatch.setattr(mailbox, "deliver_to_live_owner", door)
        monkeypatch.setattr(s, "_upsert_incident_for_failure",
                            _REAL_UPSERT_INCIDENT_FOR_FAILURE)
        ids = iter(f"bc-{n}" for n in range(1, 10))
        monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": next(ids)})
        return notices

    def test_fail_fail_succeed_fail_notices_runs_one_and_four_only(self, run_env, monkeypatch):
        notices = self._gate_env(run_env, monkeypatch)
        results = iter([False, False, True, False])

        def scripted_run_job(job, **_kw):
            ok = next(results)
            return ((True, "raw output", "all good", None) if ok
                    else (False, "raw output", "", "script exited 1: boom"))

        monkeypatch.setattr(s, "run_job", scripted_run_job)
        job = {"id": "bc-gate", "name": "probe", "deliver": "slack:D0MAIN",
               "failure_deliver": "bot-chat", "no_agent": True}

        for _ in range(4):
            s.run_one_job(dict(job))

        assert [n["category"] for n in notices] == ["diagnostic", "diagnostic"], (
            "runs 1 and 4 notice; run 2 is withheld by the gate, run 3 succeeded")
        assert "boom" in notices[0]["message"] and "boom" in notices[1]["message"]
        assert [c["chat_id"] for c in run_env["send"]] == ["D0MAIN"], (
            "the successful run's result still reaches the deliver lane once")
        outcomes = [kw.get("delivery_outcome") for _args, kw in run_env["finished"]]
        assert outcomes == ["queued", "suppressed_acked", "delivered", "queued"]

        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-gate"]
        assert incident["state"] == "alerted"
        assert incident["alerted_at"], (
            "a durably queued Bot Chat notice must book the alert, or the repeat gate never engages")

    def test_crashed_run_durable_notice_engages_the_gate(self, run_env, monkeypatch):
        """The escaped-exception lane (_deliver_crash_failure) has the same durable-queued
        Bot Chat send and the same hole; it must engage the same gate."""
        notices = self._gate_env(run_env, monkeypatch)

        def exploding(job, **_kw):
            raise RuntimeError("engine died mid-run")

        monkeypatch.setattr(s, "run_job", exploding)
        job = {"id": "bc-crash", "name": "probe", "deliver": "slack:D0MAIN",
               "failure_deliver": "bot-chat", "no_agent": True}
        s.run_one_job(dict(job))
        s.run_one_job(dict(job))

        assert len(notices) == 1, "identical crash inside the cooldown stays withheld"
        outcomes = [kw.get("delivery_outcome") for _args, kw in run_env["finished"]]
        assert outcomes == ["queued", "suppressed_acked"]
        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-crash"]
        assert incident["state"] == "alerted" and incident["alerted_at"]

    def test_worker_lane_drains_once_and_the_next_failure_is_withheld(
            self, run_env, monkeypatch):
        """Follow-up review (2026-12-31): the worker lane is proven through the REAL drain, not just
        the enqueue argument. A managed external worker whose lane names a non-Bot-Chat target hands
        the whole notice to ``cron.delivery_queue`` and stops waiting when no gateway answers inside
        its budget (``_terminalize_wait_timeout`` leaves a never-attempted row queued); the gateway
        drain then performs the ONE send and books it. The row must carry the incident id, because
        the drain marks exactly that key on the real send — without it the marking was a silent
        no-op on this lane — and the next identical failure must be withheld afterwards."""
        notices = self._gate_env(run_env, monkeypatch)
        from cron import delivery_queue

        monkeypatch.setattr(delivery_queue, "DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS", 0.0)
        monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
        monkeypatch.setattr(s, "run_job", _failing_run_job("worker lane boom"))
        executions = iter(["w-1", "w-2"])
        monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": next(executions)})
        job = {"id": "bc-worker", "name": "probe", "deliver": "slack:D0MAIN",
               "failure_deliver": "bot-chat,slack:D0OPS", "no_agent": True}

        monkeypatch.setenv("_HERMES_CRON_EXTERNAL_WORKER", "w-1")
        s.run_one_job(dict(job))

        row = delivery_queue.get_status("w-1")
        assert row is not None and row["status"] == "pending", (
            "with no gateway waiting, the notice stays queued for the drain")
        assert json.loads(row["job_json"]).get("_failure_incident_id"), (
            "the queue row must carry the incident id the drain books on the real send")
        assert run_env["send"] == [] and notices == [], "the worker sent nothing itself"

        assert s.drain_delivery_queue(adapters={}, loop=None) == 1
        assert [c["chat_id"] for c in run_env["send"]] == ["D0OPS"]
        assert [n["category"] for n in notices] == ["diagnostic"]
        assert delivery_queue.get_status("w-1")["status"] == "delivered"
        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-worker"]
        assert incident["state"] == "alerted" and incident["alerted_at"], (
            "the drain's real send books the incident alerted")

        monkeypatch.setenv("_HERMES_CRON_EXTERNAL_WORKER", "w-2")
        s.run_one_job(dict(job))
        assert len(notices) == 1, "the next identical failure is withheld after the successful send"
        assert delivery_queue.get_status("w-2") is None, "a withheld notice is never enqueued"

    def test_drain_books_durable_receipt_when_the_other_target_refuses(self, run_env, monkeypatch):
        """The drain lane keeps admission-outcome-neutral AND gains the incident-wide rule: a row is
        still not an alert (the same invariant ``TestOutcomeBookkeeping`` pins), and when its send
        runs, a durable Bot Chat receipt books the alert even though the other destination refused.
        Agent jobs have no inline marking to lean on, so this lane's booking is the only one."""
        self._gate_env(run_env, monkeypatch)
        from cron import delivery_queue

        monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
        run_env["transport"]["alerts_success"] = False
        monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": "exec-drain"})
        alerted: list = []
        monkeypatch.setattr(s, "_mark_incident_alerted",
                            lambda incident_id, execution_id=None: alerted.append(incident_id))
        monkeypatch.setattr(s, "run_job", _failing_run_job("agent lane boom"))

        s.run_one_job({"id": "bc-drain", "name": "probe", "deliver": "slack:D0MAIN",
                       "failure_deliver": "bot-chat,slack:alerts"})

        assert alerted == [], "queue admission alone must NOT mark incident alerted"
        assert run_env["send"] == []
        assert s.drain_delivery_queue(adapters={}, loop=None) == 1

        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-drain"]
        assert alerted == [incident["id"]], (
            "the drained send told the owner (Bot Chat receipt), so the incident is alerted "
            "even though the other destination refused")
        assert delivery_queue.get_status("exec-drain")["status"] == "failed", (
            "the ledger still records the refusing destination's error")

    def test_parked_receipt_engages_the_gate(self, run_env, monkeypatch):
        """Follow-up review: parked receipts are covered on their own terms. The target profile's
        gateway being down parks the notice (``cron.bot_chat_legacy.park``, which records the same
        durable ``queued`` receipt at ``cron/bot_chat_legacy.py:112-114`` for ``drain_legacy_pending``
        to admit later). Nothing reached the chat yet, yet this is the alert on the lane that has no
        other booking site: the next identical failure stays withheld."""
        notices = self._gate_env(run_env, monkeypatch)
        from bots import live_delivery as mailbox
        from cron import bot_chat_legacy

        def no_gateway(_home):
            raise ValueError("no live Bot Chat owner")

        monkeypatch.setattr(mailbox, "find_canonical_live_owner", no_gateway)
        monkeypatch.setattr(s, "run_job", _failing_run_job("target profile not running"))
        job = {"id": "bc-park", "name": "probe", "deliver": "slack:D0MAIN",
               "failure_deliver": "bot-chat", "no_agent": True}

        s.run_one_job(dict(job))
        outcomes = [kw.get("delivery_outcome") for _args, kw in run_env["finished"]]
        assert outcomes == ["queued"]
        pending = bot_chat_legacy._records(
            s._get_hermes_home() / "cron" / "bot_chat_pending", ("queued",))
        assert len(pending) == 1 and "target profile not running" in pending[0][1]["content"], (
            "the notice is parked durably, awaiting a later tick")
        assert notices == [], "nothing was admitted yet: the park is the whole disposition"

        s.run_one_job(dict(job))
        assert notices == [], "the identical failure is withheld while the park is held"
        outcomes = [kw.get("delivery_outcome") for _args, kw in run_env["finished"]]
        assert outcomes == ["queued", "suppressed_acked"]
        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-park"]
        assert incident["state"] == "alerted" and incident["alerted_at"]

    def test_mixed_lane_refusing_destination_still_books_alerted_once(self, run_env, monkeypatch):
        """The mixed-target case from the discussion: with
        ``failure_deliver: bot-chat,slack:alerts`` the Bot Chat receipt is kept and the Slack error
        makes the outcome ``failed``, so an outcome-keyed gate never engaged and the owner was pinged
        on every run. Owner-approved semantics (#177019 review 2026-12-31): the incident is alerted
        as a whole — the cost is that the refusing destination's retry waits for the cooldown, which
        is why no per-destination machinery was added."""
        notices = self._gate_env(run_env, monkeypatch)
        run_env["transport"]["alerts_success"] = False
        monkeypatch.setattr(s, "run_job", _failing_run_job("mixed lane boom"))
        job = {"id": "bc-mixed", "name": "probe", "deliver": "slack:D0MAIN",
               "failure_deliver": "bot-chat,slack:alerts", "no_agent": True}

        s.run_one_job(dict(job))
        s.run_one_job(dict(job))

        assert [n["category"] for n in notices] == ["diagnostic"], (
            "one durable Bot Chat notice; the second identical failure is withheld")
        assert [c["chat_id"] for c in run_env["send"]] == ["alerts"], (
            "the refusing destination is tried on the first failure only — its retry waits for the "
            "cooldown (the accepted trade-off)")
        outcomes = [kw.get("delivery_outcome") for _args, kw in run_env["finished"]]
        assert outcomes == ["failed", "suppressed_acked"], (
            "the ledger keeps the refusing destination's error as the run's outcome")
        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-mixed"]
        assert incident["state"] == "alerted" and incident["alerted_at"], (
            "the owner was told: a durable Bot Chat receipt books the alert even when another "
            "destination refused")

    def test_crashed_mixed_lane_books_alerted_once(self, run_env, monkeypatch):
        """Same incident-wide rule on the escaped-exception lane: a crash whose mixed failure lane
        left a durable Bot Chat receipt while Slack refused must not re-ping every run."""
        notices = self._gate_env(run_env, monkeypatch)
        run_env["transport"]["alerts_success"] = False

        def exploding(job, **_kw):
            raise RuntimeError("engine died mid-run")

        monkeypatch.setattr(s, "run_job", exploding)
        job = {"id": "bc-crash-mixed", "name": "probe", "deliver": "slack:D0MAIN",
               "failure_deliver": "bot-chat,slack:alerts", "no_agent": True}

        s.run_one_job(dict(job))
        s.run_one_job(dict(job))

        assert len(notices) == 1
        outcomes = [kw.get("delivery_outcome") for _args, kw in run_env["finished"]]
        assert outcomes == ["failed", "suppressed_acked"]
        from cron.incidents import list_incidents
        (incident,) = [row for row in list_incidents() if row["job_id"] == "bc-crash-mixed"]
        assert incident["state"] == "alerted" and incident["alerted_at"]
