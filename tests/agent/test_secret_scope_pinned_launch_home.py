"""The launch home is pinned once the process serves several profiles (#119242).

``hermes_constants.pin_process_hermes_home`` (salvaged from #119129) gives the four routed-profile
decisions one stable launch-home identity; ``set_multiplex_active(True)`` pins it automatically for
a multiplexing gateway/dashboard, since neither calls the pin itself. Two contracts around that:

* ``get_process_hermes_home()`` / ``get_hermes_home()`` keep following ``HERMES_HOME`` while the
  pin holds — a host's env mirror exists so override-less readers see the served profile, and an
  env-only home switch (``profiles._cleanup_gateway_service``) must not resolve to the launch home.
* Deactivation releases only the pin activation itself created: an embedding host's explicit pin
  survives the transient toggles in ``gateway_migrate._multiplex_read_mode`` and cron workers.
* What Hermes froze for routing by itself is never reported as the host's pin.
"""
from __future__ import annotations

import pytest

import hermes_constants
from agent.secret_scope import serves_routed_profile, set_multiplex_active
from hermes_constants import (
    get_hermes_home,
    get_process_hermes_home,
    get_routing_process_hermes_home,
    pinned_process_hermes_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)


@pytest.fixture
def homes(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    served = tmp_path / "profiles" / "served"
    launch.mkdir()
    served.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(hermes_constants, "_PINNED_PROCESS_HERMES_HOME", None, raising=False)
    return launch, served


def test_multiplex_activation_pins_the_launch_home_but_env_readers_still_follow_the_env(homes, monkeypatch):
    launch, served = homes
    set_multiplex_active(True)
    monkeypatch.setenv("HERMES_HOME", str(served))  # the host's per-turn mirror
    set_multiplex_active(True)  # a repeated activation neither moves the frozen home nor loses track of it
    assert get_routing_process_hermes_home() == launch
    # Only routing DECISIONS are frozen; override-less readers see what the env names.
    assert get_process_hermes_home() == served
    assert get_hermes_home() == served
    set_multiplex_active(False)
    # The auto-pin is released with the mode: a standalone process follows the env again.
    assert get_routing_process_hermes_home() == served
    token = set_hermes_home_override(served)
    try:
        assert not serves_routed_profile()
    finally:
        reset_hermes_home_override(token)


def test_an_explicit_host_pin_survives_a_transient_multiplex_toggle(homes, monkeypatch):
    """#119242 contract: the embedding host pins once; ``_multiplex_read_mode`` / a cron worker
    flipping the mode True→False in the same process must not drop it."""
    launch, served = homes
    hermes_constants.pin_process_hermes_home(launch)
    monkeypatch.setenv("HERMES_HOME", str(served))
    token = set_hermes_home_override(served)
    try:
        set_multiplex_active(True)
        set_multiplex_active(False)
        assert get_routing_process_hermes_home() == launch
        assert serves_routed_profile()
    finally:
        reset_hermes_home_override(token)


def test_a_host_pin_of_the_home_multiplexing_already_froze_is_the_hosts_and_outlives_it(homes, monkeypatch):
    launch, served = homes
    set_multiplex_active(True)
    assert pinned_process_hermes_home() is None
    assert hermes_constants.process_hermes_home_is_pinned()
    hermes_constants.pin_process_hermes_home(launch)  # the very home already frozen
    assert pinned_process_hermes_home() == launch
    set_multiplex_active(False)
    monkeypatch.setenv("HERMES_HOME", str(served))
    assert pinned_process_hermes_home() == get_routing_process_hermes_home() == launch


def test_a_migrations_home_swap_keeps_routing_on_the_launch_home_without_a_host_pin(homes):
    """``_home_env`` freezes routing too; a multiplex toggle inside it must not release what the swap froze."""
    from hermes_cli.gateway_migrate import _home_env, _multiplex_read_mode
    launch, served = homes
    with _home_env(served):
        with _multiplex_read_mode():
            assert (get_routing_process_hermes_home(), pinned_process_hermes_home()) == (launch, None)
        assert (get_routing_process_hermes_home(), pinned_process_hermes_home()) == (launch, None)
        assert get_process_hermes_home() == served
        hermes_constants.pin_process_hermes_home(launch)
    assert pinned_process_hermes_home() == launch


def test_leaving_multiplexing_does_not_release_an_equal_pin_made_since(homes):
    from hermes_cli.gateway_migrate import _home_env
    launch, served = homes
    set_multiplex_active(True)
    hermes_constants.pin_process_hermes_home(None)
    with _home_env(served):  # freezes the same path again, as its own pin
        set_multiplex_active(False)
        assert get_routing_process_hermes_home() == launch
    assert not hermes_constants.process_hermes_home_is_pinned()


@pytest.mark.parametrize("blank", ["", " \t"])
def test_a_blank_pin_pins_nothing_for_any_reader(homes, monkeypatch, blank):
    """Every reader of the pin agrees, so multiplexing still freezes the launch home over a host's blank one."""
    launch, served = homes
    hermes_constants.pin_process_hermes_home(blank)
    assert not hermes_constants.process_hermes_home_is_pinned()
    assert pinned_process_hermes_home() is None
    assert get_routing_process_hermes_home() == launch
    set_multiplex_active(True)
    try:
        monkeypatch.setenv("HERMES_HOME", str(served))
        assert get_routing_process_hermes_home() == launch
    finally:
        set_multiplex_active(False)
