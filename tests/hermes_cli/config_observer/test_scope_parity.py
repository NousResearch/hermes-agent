"""F05: the observer keeps the real expansion semantics of profiles and managed config.

Today ``_effective`` expands the user layer AND the managed overlay through ``_env_ref_lookup``,
so under a bound profile scope (``BoundSecrets``) both see the profile's value; unscoped, both see
the process env. The older "managed refs resolve against the process env only" comment is not
what the code does, and the observer must not turn it into a new rule. The owner captures both
views from the same lookup; the observer document then equals the writer's.
"""
from __future__ import annotations

import pytest

import agent.secret_scope  # loads the scope-aware lookup _env_ref_lookup consults
from hermes_cli import config as _config
from hermes_cli import config_effective, managed_scope
from hermes_cli.config_env_refs import _env_ref_lookup
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.model import thaw
from hermes_scope import BoundSecrets, pop_state, push_state
from tests.hermes_cli.config_observer.support import context

USER = "display:\n  user: ${OBS_NAME}\n  plain: fixed\n"
MANAGED = "display:\n  managed: ${OBS_NAME}\n"


@pytest.fixture
def layers(tmp_path, monkeypatch):
    home, managed = tmp_path / "home", tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    (home / "config.yaml").write_text(USER, encoding="utf-8")
    (managed / "config.yaml").write_text(MANAGED, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("OBS_NAME", "launch-value")
    managed_scope.invalidate_managed_cache()
    yield home, managed
    managed_scope.invalidate_managed_cache()


def _owner_capture(home, managed):
    """What an owner does in its own context: look up exactly the names each layer references."""
    import hermes_yaml
    user_raw = hermes_yaml.safe_load(USER)
    managed_raw = hermes_yaml.safe_load(MANAGED)
    user_view = {k: v for k, v in _config._env_ref_snapshot(user_raw).items() if v is not None}
    managed_view = {k: v for k, v in _config._env_ref_snapshot(managed_raw).items() if v is not None}
    return context(home, managed_dir=managed, user_env=user_view, managed_env=managed_view), user_raw


def test_unscoped_user_and_managed_both_expand_from_the_process_env(layers):
    home, managed = layers
    ctx, user_raw = _owner_capture(home, managed)
    observed = thaw(acquire_file(ctx).snapshot.document)
    assert observed == config_effective._effective(user_raw)
    assert observed["display"] == {"user": "launch-value", "plain": "fixed", "managed": "launch-value"}


def test_bound_profile_scope_expands_user_and_managed_from_the_same_secrets(layers):
    home, managed = layers
    token = push_state(home=str(home), secrets=BoundSecrets({"OBS_NAME": "profile-value"}, str(home)))
    try:
        assert _env_ref_lookup("OBS_NAME") == "profile-value"
        ctx, user_raw = _owner_capture(home, managed)
        writer = config_effective._effective(user_raw)
    finally:
        pop_state(token)
    observed = thaw(acquire_file(ctx).snapshot.document)
    assert observed == writer
    assert observed["display"]["user"] == observed["display"]["managed"] == "profile-value"


def test_observer_evaluation_reads_no_process_env(layers, monkeypatch):
    home, managed = layers
    ctx = context(home, managed_dir=managed, user_env={"OBS_NAME": "captured"},
                  managed_env={"OBS_NAME": "captured"})
    monkeypatch.setenv("OBS_NAME", "changed-after-capture")
    assert acquire_file(ctx).snapshot.document["display"]["managed"] == "captured"
