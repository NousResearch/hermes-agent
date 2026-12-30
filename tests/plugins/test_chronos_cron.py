"""Unit tests for the Chronos NAS-mediated cron provider (Phase 4D).

All NAS calls are mocked — ZERO live network. These prove:
  - is_available is config-only (no network), false without config.
  - one-shot arming sends the right provision payload (incl. sub-minute fires —
    the agent owns the time, so there's no 1-minute floor), with the ROOT config's
    callback_url over a named profile's stale copy.
  - reconcile arms missing, cancels orphaned, skips paused.
  - fire_due re-arms the next one-shot after a successful run, and repeat-N
    (job gone) stops re-arming.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.chronos_fixtures import (
    ROOT_CHRONOS, STALE_CHRONOS, enter_stale_profile, root_and_stale_profile, write_chronos_config)


@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    yield tmp_path


class FakeClient:
    """Stands in for the NAS client, capturing calls."""

    def __init__(self):
        self.provisions = []
        self.cancels = []
        self._armed = []

    def provision(self, *, job_id, fire_at, agent_callback_url, dedup_key):
        self.provisions.append({
            "job_id": job_id, "fire_at": fire_at,
            "agent_callback_url": agent_callback_url, "dedup_key": dedup_key,
        })
        return {"schedule_id": f"sched-{job_id}"}

    def cancel(self, *, job_id):
        self.cancels.append(job_id)
        return {}

    def list_armed(self):
        return list(self._armed)


@pytest.fixture
def chronos(monkeypatch):
    """A ChronosCronScheduler with a fake NAS client capturing calls."""
    from plugins.cron_providers.chronos import ChronosCronScheduler

    prov = ChronosCronScheduler()
    fake = FakeClient()
    prov._client = fake
    # callback_url is read via _cfg; patch the module helper to avoid config.
    monkeypatch.setattr("plugins.cron_providers.chronos._cfg",
                        lambda *k, default="": "https://agent.example/" if k[-1] == "callback_url" else "https://portal.test")
    return prov, fake


# -- is_available -------------------------------------------------------------

def test_is_available_false_without_config(temp_home, monkeypatch):
    from plugins.cron_providers.chronos import ChronosCronScheduler

    monkeypatch.setattr("plugins.cron_providers.chronos._cfg", lambda *k, default="": "")
    assert ChronosCronScheduler().is_available() is False


_WORKER_PROBE = """
import logging, sys
logging.basicConfig(stream=sys.stdout, level=logging.WARNING, format="LOG %(name)s %(message)s")
from agent.safe_worker_policy import _bind_worker_config
_bind_worker_config({"cron": {"chronos": {"portal_url": "https://portal.test", "callback_url": "https://cb.test"}}})
from plugins.cron_providers.chronos import ChronosCronScheduler
print("available", ChronosCronScheduler().is_available(), ChronosCronScheduler().is_available())
"""


def test_a_refused_root_read_is_logged_once_before_falling_back_to_the_ticker(tmp_path):
    """A managed worker serving a named profile cannot read the root config: Chronos reports
    unavailable (the ticker fires) and says why once, instead of falling back silently."""
    profile = tmp_path / "profiles" / "work"
    profile.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo), "HERMES_HOME": str(profile)}
    out = subprocess.run(
        [sys.executable, "-c", _WORKER_PROBE], cwd=repo, env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=60, check=True, stdin=subprocess.DEVNULL,
    ).stdout
    refusals = [line for line in out.splitlines() if line.startswith("LOG cron.chronos") and "root config" in line]

    assert "available False False" in out
    assert len(refusals) == 1
    assert "https://cb.test" not in refusals[0]


# -- arming -------------------------------------------------------------------

def test_arm_one_shot_sends_provision(chronos):
    prov, fake = chronos
    prov._arm_one_shot({"id": "j1", "next_run_at": "2026-06-18T12:00:00+00:00"})

    assert len(fake.provisions) == 1
    p = fake.provisions[0]
    assert p["job_id"] == "j1"
    assert p["fire_at"] == "2026-06-18T12:00:00+00:00"
    assert p["dedup_key"] == "j1:2026-06-18T12:00:00+00:00"
    assert p["agent_callback_url"] == "https://agent.example/"


def _arm_from_config():
    """Arm one job through the real config read (no ``_cfg`` patch); returns the provision sent."""
    from plugins.cron_providers.chronos import ChronosCronScheduler

    prov = ChronosCronScheduler()
    prov._client = fake = FakeClient()
    prov._arm_one_shot({"id": "j1", "next_run_at": "2026-11-03T09:00:00+00:00"})
    return fake.provisions[0]


def test_profile_arms_with_the_root_callback_url_not_its_stale_copy(tmp_path, monkeypatch):
    """A profile copied from another agent (or from before a host move) must present THIS
    machine's dashboard URL, which NAS seeds into the root config; NAS 400s any other URL."""
    enter_stale_profile(tmp_path, monkeypatch)

    assert _arm_from_config()["agent_callback_url"] == ROOT_CHRONOS["callback_url"]


def test_profile_verifies_socket_fires_with_the_root_settings(tmp_path, monkeypatch):
    """The gateway's ``cron-fire`` control-socket verb verifies through ``verify_fire``: run as a
    profile, it must check the root's audience, JWKS and issuer like both HTTP fire routes."""
    from plugins.cron_providers.chronos import ChronosCronScheduler

    enter_stale_profile(tmp_path, monkeypatch)
    seen = {}
    monkeypatch.setattr("plugins.cron_providers.chronos.verify.get_fire_verifier",
                        lambda: lambda **kw: seen.update(kw) or {"sub": "fire"})

    assert ChronosCronScheduler().verify_fire("tok") == {"sub": "fire"}
    assert seen == {"token": "tok", "expected_audience": ROOT_CHRONOS["expected_audience"],
                    "jwks_or_key": ROOT_CHRONOS["nas_jwks_url"], "issuer": ROOT_CHRONOS["portal_url"]}


def test_root_config_refs_expand_from_the_root_secrets_inside_a_profile_scope(tmp_path, monkeypatch):
    """A multiplexed request for a profile binds that profile's home AND its secret scope; a
    ``${VAR}`` in the root config must still expand from the root's ``.env``, not the profile's."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root, profile = root_and_stale_profile(tmp_path)
    write_chronos_config(root, {**ROOT_CHRONOS, "callback_url": "${CHRONOS_CALLBACK_URL}"})
    (root / ".env").write_text(f"CHRONOS_CALLBACK_URL={ROOT_CHRONOS['callback_url']}\n", encoding="utf-8")
    (profile / ".env").write_text(f"CHRONOS_CALLBACK_URL={STALE_CHRONOS['callback_url']}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))  # the multiplexed gateway's launch home

    home_token = set_hermes_home_override(str(profile))
    secret_token = set_secret_scope(build_profile_secret_scope(profile), profile_home=str(profile))
    try:
        provision = _arm_from_config()
    finally:
        reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)
    assert provision["agent_callback_url"] == ROOT_CHRONOS["callback_url"]


def test_register_job_arms_only_the_created_job(chronos):
    prov, fake = chronos
    job = {"id": "created", "next_run_at": "2026-06-18T12:00:00+00:00"}

    prov.register_job(job)

    assert [p["job_id"] for p in fake.provisions] == ["created"]


def test_register_job_propagates_provision_failure(chronos):
    prov, fake = chronos

    def fail_provision(**kwargs):
        raise RuntimeError("provision rejected")

    fake.provision = fail_provision

    with pytest.raises(RuntimeError, match="provision rejected"):
        prov.register_job(
            {"id": "created", "next_run_at": "2026-06-18T12:00:00+00:00"}
        )


# -- reconcile ----------------------------------------------------------------

def test_identity_rejection_hands_fires_to_the_builtin_ticker(temp_home, chronos, monkeypatch, caplog):
    """Regression for #97494: NAS answering 403 invalid_client is a deterministic identity rejection
    (the auth.json token is not this instance's provisioned agent), not a transient. The provider
    must say so ONCE with the remedy, stop calling NAS, and start the built-in ticker so jobs still
    fire on time instead of only via the late misfire sweep."""
    import threading

    from plugins.cron_providers.chronos._nas_client import NasCronClientError

    prov, fake = chronos
    calls = []

    def rejected(**kw):
        calls.append(kw["job_id"])
        raise NasCronClientError(
            "POST /api/agent-cron/provision returned 403: invalid_client",
            status=403, error_code="invalid_client")

    fake.provision = rejected
    jobs = [
        {"id": "a", "enabled": True, "next_run_at": "2026-06-18T12:00:00+00:00", "state": "scheduled"},
        {"id": "b", "enabled": True, "next_run_at": "2026-06-18T12:05:00+00:00", "state": "scheduled"},
    ]
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: jobs)
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: next(j for j in jobs if j["id"] == jid))
    monkeypatch.setattr("cron.executions.recover_interrupted_executions", lambda: 0)
    ticker_started = threading.Event()
    monkeypatch.setattr(
        "cron.scheduler_provider.InProcessCronScheduler.start",
        lambda self, stop_event, **kw: ticker_started.set())

    stop = threading.Event()
    with caplog.at_level("WARNING", logger="cron.chronos"):
        prov.start(stop, adapters={"x": 1}, loop=None, interval=7)
    assert ticker_started.wait(2.0), "the built-in ticker must take over this process's fires"
    assert calls == ["a"], "after the first rejection NAS is left alone"
    identity_msgs = [r.message for r in caplog.records if "re-login" in r.message]
    assert len(identity_msgs) == 1 and "built-in cron ticker" in identity_msgs[0]

    # Job creation and re-arms no longer reach NAS (and no longer fail the create).
    prov.register_job({"id": "c", "next_run_at": "2026-06-18T12:10:00+00:00"})
    prov.on_jobs_changed()
    assert calls == ["a"]


def test_transient_provision_failure_does_not_degrade(temp_home, chronos, monkeypatch):
    """A 5xx / transport error is retried on the next reconcile; only 403 invalid_client degrades."""
    from plugins.cron_providers.chronos._nas_client import NasCronClientError

    prov, fake = chronos
    attempts = []

    def flaky(**kw):
        attempts.append(kw["job_id"])
        raise NasCronClientError("POST /api/agent-cron/provision returned 502: upstream", status=502)

    fake.provision = flaky
    jobs = [{"id": "a", "enabled": True, "next_run_at": "2026-06-18T12:00:00+00:00", "state": "scheduled"}]
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: jobs)
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: jobs[0])

    prov.reconcile()
    prov.reconcile()
    assert attempts == ["a", "a"] and prov._identity_rejected is False


@pytest.mark.parametrize("portal", ["", 123])
def test_wake_recovers_after_disarm_with_invalid_portal(monkeypatch, portal):
    from plugins.cron_providers import chronos
    from plugins.cron_providers.chronos._nas_client import NasCronClient, NasCronClientError

    provider = chronos.ChronosCronScheduler()
    config = {"callback_url": "https://agent.example/", "portal_url": portal}
    monkeypatch.setattr(chronos, "_cfg", lambda key: config.get(key, ""))
    calls = []

    def request(client, method, path, **kwargs):
        calls.append(client.portal_url)
        return {"schedule_id": "receipt"}

    monkeypatch.setattr(NasCronClient, "_request", request)
    with pytest.raises(NasCronClientError):
        provider.unregister_job("old")
    config["portal_url"] = "https://portal.example"
    assert provider.register_ticker_wake("2026-12-28T12:34:00+00:00")
    assert calls == [config["portal_url"]]


def test_reconcile_arms_all_enabled(temp_home, chronos, monkeypatch):
    prov, fake = chronos
    jobs = [
        {"id": "a", "enabled": True, "next_run_at": "2026-06-18T12:00:00+00:00", "state": "scheduled"},
        {"id": "b", "enabled": True, "next_run_at": "2026-06-18T12:05:00+00:00", "state": "scheduled"},
    ]
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: jobs)
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: next(j for j in jobs if j["id"] == jid))

    # A cold reconcile should cancel orphaned job triggers and preserve the host alarm.
    fake._armed = [{"job_id": "__hermes_ticker_wake_v1__"}, {"job_id": "orphan"}]
    prov.reconcile()
    assert {p["job_id"] for p in fake.provisions} == {"a", "b"}
    assert fake.cancels == ["orphan"]


# -- fire_due re-arm ----------------------------------------------------------

def test_fire_due_rearms_next_oneshot(chronos, monkeypatch):
    prov, fake = chronos
    # Keep the two-phase provider flow intact while stubbing durable admission
    # and the shared runner body.
    monkeypatch.setattr(
        "cron.scheduler_provider.CronScheduler.claim_fire",
        lambda self, jid, **kw: {"id": jid, "execution_id": "exec-1"},
    )
    monkeypatch.setattr(
        "cron.scheduler_provider.CronScheduler.fire_claimed",
        lambda self, job, **kw: True,
    )
    monkeypatch.setattr("cron.jobs.get_job",
                        lambda jid: {"id": jid, "enabled": True, "next_run_at": "2026-06-18T12:05:00+00:00"})

    assert prov.fire_due("j1") is True
    assert [p["job_id"] for p in fake.provisions] == ["j1"]
    assert fake.provisions[0]["fire_at"] == "2026-06-18T12:05:00+00:00"


def test_fire_due_rearms_after_claimed_job_failure(chronos, monkeypatch, tmp_path):
    """A claimed attempt is consumed even when the job pipeline reports failure."""
    from cron import executions

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")
    prov, fake = chronos
    claimed = {"id": "j1", "fire_claim": {"by": "owner-1"}}
    persisted = {
        "id": "j1",
        "enabled": True,
        "next_run_at": "2026-06-18T12:05:00+00:00",
    }

    monkeypatch.setattr("cron.jobs.claim_job_for_fire", lambda jid, **kw: claimed)
    monkeypatch.setattr("cron.scheduler.run_one_job", lambda *args, **kwargs: False)
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: persisted)

    assert prov.fire_due("j1") is True
    assert [provision["job_id"] for provision in fake.provisions] == ["j1"]


def test_fire_due_forwards_manual_force_to_claim(chronos, monkeypatch):
    """A manual force fire must reach the store claim as force=True."""
    prov, _fake = chronos
    seen = []
    monkeypatch.setattr(
        "cron.jobs.claim_job_for_fire",
        lambda jid, **kw: seen.append(kw) or False,
    )
    monkeypatch.setattr(
        "cron.executions.create_execution",
        lambda jid, source: {"id": "exec-1"},
    )

    assert prov.fire_due("j1", force=True) is False
    assert seen == [{"return_job": True, "force": True}]


# -- provider capability classification ----------------------------------------

def test_chronos_is_split_fire_capable(chronos):
    """Regression: Chronos must be classified as a split-aware provider so the
    fire webhook uses durable claim admission (not the legacy fire_due path).
    Chronos deliberately has NO fire_due override — its re-arm logic lives in
    fire_claimed, which the split path invokes."""
    from cron.scheduler_provider import provider_supports_force_fire, provider_supports_split_fire

    prov, _fake = chronos
    assert provider_supports_split_fire(prov) is True
    assert provider_supports_force_fire(prov) is True


def test_fire_claimed_no_rearm_when_run_failed(chronos, monkeypatch):
    prov, fake = chronos
    monkeypatch.setattr(
        "cron.scheduler_provider.CronScheduler.fire_claimed",
        lambda self, job, **kw: False,
    )

    assert prov.fire_claimed({"id": "j1"}) is False
    assert fake.provisions == []


def test_fire_claimed_no_rearm_when_job_gone(chronos, monkeypatch):
    prov, fake = chronos
    monkeypatch.setattr(
        "cron.scheduler_provider.CronScheduler.fire_claimed",
        lambda self, job, **kw: True,
    )
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: None)

    assert prov.fire_claimed({"id": "j1"}) is True
    assert fake.provisions == []


def test_wake_replacement_survives_replayed_receipts(chronos, monkeypatch):
    provider, client = chronos
    seen, armed = set(), {}
    callback = "https://agent.example/"
    monkeypatch.setattr("plugins.cron_providers.chronos._cfg", lambda key: callback)

    def provision(**request):
        if request["dedup_key"] not in seen:
            seen.add(request["dedup_key"])
            armed[request["job_id"]] = request["fire_at"], request["agent_callback_url"]
        return {"schedule_id": "receipt"}

    monkeypatch.setattr(client, "provision", provision)
    monkeypatch.setattr(client, "cancel", lambda job_id: armed.pop(job_id))
    first, later = "2026-12-28T12:34:00+00:00", "2026-12-28T14:34:00+00:00"
    for when in (first, later, first):
        assert provider.register_ticker_wake(when)
        assert armed == {provider.TICKER_WAKE_ID: (when, callback)}
        before = seen.copy()
        assert provider.register_ticker_wake(when)
        assert seen == before
    provider.unregister_ticker_wake()
    assert provider.register_ticker_wake(first)
    assert armed == {provider.TICKER_WAKE_ID: (first, callback)}
    # A changed callback at the same instant needs a new receipt, too.
    callback = "https://moved.example/"
    assert provider.register_ticker_wake(first)
    assert armed == {provider.TICKER_WAKE_ID: (first, callback)}
    for callback in ("", 123):
        assert not provider.register_ticker_wake(first)
