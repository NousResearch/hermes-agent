"""GET /api/env reports whether the runtime can resolve a key, not only whether ``.env`` holds it.

``is_set`` means "present in this profile's ``.env``" and drives the Keys page's edit affordance, so
it keeps that meaning. A key supplied by the process environment or by an external secret source
(``secrets.command``, a vault plugin) is resolved by ``get_secret`` under the profile scope at
runtime, yet the listing called it unset. ``configured`` / ``source`` report what the runtime
resolves, without ever returning the value.
"""

import os

import pytest
from fastapi.testclient import TestClient

import hermes_cli.config as _cfg_mod
import hermes_cli.env_loader as _env_loader
import hermes_cli.web_server_messaging as _web_server_messaging
from hermes_cli.web_server import _SESSION_TOKEN, app
from hermes_constants import get_hermes_home, hermes_home_key

client = TestClient(app)
HEADERS = {"X-Hermes-Session-Token": _SESSION_TOKEN}
KEY = "ELEVENLABS_API_KEY"
VALUE = "test-elevenlabs-value-0123456789"


def _row(monkeypatch, env_on_disk):
    monkeypatch.setattr(_cfg_mod, "load_env", lambda: dict(env_on_disk))
    monkeypatch.setattr(_web_server_messaging, "_channel_managed_env_keys", lambda: set())
    resp = client.get("/api/env", headers=HEADERS)
    assert resp.status_code == 200
    row = resp.json()[KEY]
    assert VALUE not in str(row)  # presence only, never the value
    return row


def test_key_only_in_dotenv_is_set_and_configured(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    row = _row(monkeypatch, {KEY: VALUE})
    assert (row["is_set"], row["configured"], row["source"]) == (True, True, "env_file")


def test_key_from_process_environment_is_configured_not_set(monkeypatch):
    monkeypatch.setenv(KEY, VALUE)
    row = _row(monkeypatch, {})
    assert (row["is_set"], row["configured"], row["source"]) == (False, True, "environment")


def test_key_from_secret_source_is_configured_not_set(monkeypatch):
    monkeypatch.setenv(KEY, VALUE)  # the process-global apply path writes source values here
    home = hermes_home_key(get_hermes_home())
    monkeypatch.setitem(_env_loader._SECRET_SOURCE_VALUES_BY_HOME, home, {KEY: VALUE})
    row = _row(monkeypatch, {})
    assert (row["is_set"], row["configured"], row["source"]) == (False, True, "secret_source")


def test_absent_key_is_neither(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    assert KEY not in os.environ
    row = _row(monkeypatch, {})
    assert (row["is_set"], row["configured"], row["source"]) == (False, False, None)

@pytest.fixture
def worker_profile(monkeypatch, _isolate_hermes_home):
    """A named secondary profile with an empty ``.env``."""
    from hermes_cli import profiles

    default_home = get_hermes_home()
    worker_home = default_home / "profiles" / "worker_beta"
    worker_home.mkdir(parents=True, exist_ok=True)
    (worker_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (worker_home / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: default_home / "profiles")
    monkeypatch.setattr(_web_server_messaging, "_channel_managed_env_keys", lambda: set())
    return worker_home


def _profile_row(profile):
    resp = client.get("/api/env", params={"profile": profile}, headers=HEADERS)
    assert resp.status_code == 200
    row = resp.json()[KEY]
    assert VALUE not in str(row)
    return row


def test_secondary_profile_secret_source_is_configured(monkeypatch, worker_profile):
    monkeypatch.delenv(KEY, raising=False)

    def _hydrate(home):  # stand-in for the profile's configured secrets.command
        values = {KEY: VALUE} if hermes_home_key(home) == hermes_home_key(worker_profile) else {}
        monkeypatch.setitem(_env_loader._SECRET_SOURCE_VALUES_BY_HOME, hermes_home_key(home), values)
        return dict(values)

    monkeypatch.setattr(_env_loader, "hydrate_profile_secret_sources", _hydrate)
    row = _profile_row("worker_beta")
    assert (row["is_set"], row["configured"], row["source"]) == (False, True, "secret_source")


def test_secondary_profile_does_not_borrow_launch_environment(monkeypatch, worker_profile):
    monkeypatch.setenv(KEY, VALUE)  # the dashboard's own profile has it; the worker does not
    row = _profile_row("worker_beta")
    assert (row["is_set"], row["configured"], row["source"]) == (False, False, None)
