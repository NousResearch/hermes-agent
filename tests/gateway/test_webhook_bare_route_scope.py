"""A bare ``/webhooks/<route>`` belongs to the default profile (multi-profile-gateways § HTTP-inbound).

Under multiplex an unscoped secret read fails closed, so once any plugin registers an env passthrough
name (the Raft adapter registers ``RAFT_PROFILE`` on session start) a bare route's script used to die
with ``UnscopedSecretError`` and the webhook was silently dropped.
"""
import json

import pytest

from agent import secret_scope
from gateway.platforms.webhook import WebhookAdapter
from gateway.platforms.webhook_filters import WebhookRouteProcessor


@pytest.fixture
def default_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "scripts").mkdir(parents=True)
    (home / ".env").write_text("PASSTHROUGH_PROBE=from-default-env\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("PASSTHROUGH_PROBE", "from-default-env")  # multiplex: os.environ == default profile
    monkeypatch.setattr("hermes_cli.profiles._get_default_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.profiles._get_profiles_root", lambda: home / "profiles")
    monkeypatch.setattr("terminal_backends.env_passthrough._allowed_env_vars", set())
    return home


@pytest.fixture
def multiplex():
    token = secret_scope.set_multiplex_context(True)
    try:
        yield
    finally:
        secret_scope.reset_multiplex_context(token)


def _probe_script(home):
    script = home / "scripts" / "probe.py"
    script.write_text(
        "import json, os, sys\nsys.stdin.read()\n"
        "print(json.dumps({'probe': os.environ.get('PASSTHROUGH_PROBE')}))\n", encoding="utf-8")
    return str(script)


def test_bare_route_script_runs_after_a_passthrough_name_is_registered(default_home, multiplex):
    from terminal_backends.env_passthrough import register_env_passthrough
    register_env_passthrough(["PASSTHROUGH_PROBE"])
    script = _probe_script(default_home)

    with WebhookAdapter._profile_scope(None):
        accepted, transformed = WebhookRouteProcessor().run_route_script(script, {})

    assert accepted is True
    assert transformed == {"probe": "from-default-env"}


def test_bare_route_binds_the_default_profile_scope_under_multiplex(default_home, multiplex):
    assert secret_scope.current_secret_scope() is None
    with WebhookAdapter._profile_scope(None):
        assert secret_scope.current_secret_scope() is not None
        assert secret_scope.get_secret("PASSTHROUGH_PROBE") == "from-default-env"


def test_bare_route_stays_unscoped_without_multiplex(default_home):
    with WebhookAdapter._profile_scope(None):
        assert secret_scope.current_secret_scope() is None


def test_probe_script_output_is_json(default_home):
    # Guard the probe itself, so a failure above is the scope and not the fixture.
    accepted, transformed = WebhookRouteProcessor().run_route_script(_probe_script(default_home), {})
    assert accepted is True and json.dumps(transformed)
