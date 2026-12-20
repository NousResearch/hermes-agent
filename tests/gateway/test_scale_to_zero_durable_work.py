"""Cross-process work probes read every profile of this install, never a request's scope."""

from __future__ import annotations

from persistence_assembly import open_persistence, profile_scope
from tests.gateway.test_scale_to_zero_external_work import _idle_runner, gateway_is_idle


def test_profile_work_ignores_request_override_and_includes_parked_profile(tmp_path, monkeypatch):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root = tmp_path / "install"
    profile = root / "profiles" / "worker"
    profile.mkdir(parents=True)
    (root / "config.yaml").write_text("", encoding="utf-8")
    (profile / "gateway.parked").touch()
    foreign = tmp_path / "another-install"
    foreign.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    leases = open_persistence(profile_scope(home=profile)).coordination
    assert leases.try_acquire_turn_lease(session_id="conversation", holder="unknown-holder")
    token = set_hermes_home_override(str(foreign))
    try:
        assert not gateway_is_idle(_idle_runner())
        leases.release_turn_lease(session_id="conversation", holder="unknown-holder")
        other = open_persistence(profile_scope(home=foreign)).coordination
        assert other.try_acquire_turn_lease(session_id="foreign", holder="unknown-holder")
        assert gateway_is_idle(_idle_runner())
    finally:
        reset_hermes_home_override(token)
