"""POST /api/webhooks ``cron_job``: a dashboard/Desktop route can fire an EXISTING routine.

The CLI already binds a route to a cron job (``hermes webhook subscribe --cron-job``); the REST
create silently dropped the field, so the Desktop built a separate agent route instead. The binding
resolves the routine by its stable id inside the request's own profile, so another profile's
routine id is refused, and a direct-delivery route cannot also fire a routine.
"""
import json

import pytest
import hermes_yaml as yaml


@pytest.fixture(autouse=True)
def _multiplex_state_is_per_test():
    from agent import secret_scope
    from tui_gateway import launch_profile_policy

    was_active = secret_scope.is_multiplex_active()
    snapshot = launch_profile_policy._snapshot
    secret_scope.set_multiplex_active(False)
    launch_profile_policy._snapshot = None
    try:
        yield
    finally:
        secret_scope.set_multiplex_active(was_active)
        launch_profile_policy._snapshot = snapshot


@pytest.fixture
def setup(_isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from cron.jobs import create_job, use_cron_store
    from hermes_constants import get_hermes_home
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    launch = get_hermes_home()
    beta = launch / "profiles" / "worker_beta"
    beta.mkdir(parents=True)
    webhook_on = {"platforms": {"webhook": {"enabled": True, "extra": {"host": "127.0.0.1", "port": 8644}}}}
    for home in (launch, beta):
        (home / "config.yaml").write_text(yaml.safe_dump(webhook_on), encoding="utf-8")
    (beta / ".env").write_text("BETA=1\n", encoding="utf-8")
    own = create_job("summarize the event", "every 1d", name="triage")
    with use_cron_store(beta):
        foreign = create_job("beta work", "every 1d", name="beta-triage")
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client, launch, beta, own, foreign


def _routes(home):
    path = home / "webhook_subscriptions.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def test_two_routes_bind_one_routine_by_stable_id(setup):
    client, launch, _beta, own, _foreign = setup
    for name in ("github-push", "sentry-alert"):
        r = client.post("/api/webhooks", json={"name": name, "cron_job": own["id"], "deliver": "telegram",
                                               "skills": ["ignored"], "prompt": "Event: {action}"})
        assert r.status_code == 200, r.text
        assert r.json()["cron_job"] == own["id"]
    stored = _routes(launch)
    for name in ("github-push", "sentry-alert"):
        # The routine owns delivery and skills; the route keeps only the per-event context.
        assert stored[name]["cron_job"] == own["id"]
        assert stored[name]["deliver"] == "log" and stored[name]["skills"] == []
        assert stored[name]["prompt"] == "Event: {action}"
    listing = client.get("/api/webhooks").json()
    # Desktop offers a routine destination only once the list confirms the binding is honoured;
    # an older backend omits this and would save a plain agent route instead.
    assert listing["cron_job_routes"] is True
    listed = {s["name"]: s["cron_job"] for s in listing["subscriptions"]}
    assert listed == {"github-push": own["id"], "sentry-alert": own["id"]}

    # A name is not a stable id: renaming the routine must never retarget the route.
    assert client.post("/api/webhooks", json={"name": "by-name", "cron_job": "triage"}).status_code == 400
    # Direct delivery cannot also fire a routine.
    r = client.post("/api/webhooks", json={"name": "both", "cron_job": own["id"], "deliver": "telegram",
                                           "deliver_only": True})
    assert r.status_code == 400
    assert "by-name" not in _routes(launch) and "both" not in _routes(launch)


def test_routine_from_another_profile_is_refused(setup):
    client, launch, beta, own, foreign = setup
    r = client.post("/api/webhooks", json={"name": "cross", "cron_job": foreign["id"]})
    assert r.status_code == 400
    assert "cross" not in _routes(launch)
    # The same id is valid inside the profile that owns it, and lands in that profile's store.
    r = client.post("/api/webhooks?profile=worker_beta", json={"name": "own", "cron_job": foreign["id"]})
    assert r.status_code == 200, r.text
    assert _routes(beta)["own"]["cron_job"] == foreign["id"]
    r = client.post("/api/webhooks?profile=worker_beta", json={"name": "cross", "cron_job": own["id"]})
    assert r.status_code == 400
    assert "cross" not in _routes(beta)
