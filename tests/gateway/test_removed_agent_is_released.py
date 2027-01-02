"""A profile a running gateway stops serving is freed, whoever is still connected (#148333)."""
import asyncio
import gc
import sys
import weakref
from types import SimpleNamespace

import pytest

from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import close_stores_under, store_location
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.test_home_retirement import expected, seen, write_home


@pytest.mark.asyncio
async def test_unserving_a_profile_frees_its_plugins_and_its_session_owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import plugins

    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    root, homes = _reserve_homes(tmp_path, monkeypatch, names=("alpha",))
    process_ownership.reserve([home for _, home in homes])
    runner = _runner(root, homes)
    try:
        await initialize_gateway_runtime(runner)
        home = homes[1][1]
        runner._served_profile_homes, runner._served_profile_signatures = {"alpha": home}, {}
        launch = runner.session_authority
        # The Desktop's one shared socket, which stays open for days, has reached the profile.
        socket = AuthorityConnection(launch, SimpleNamespace(), {
            "user_id": "u", "profile_id": launch.profile_id, "instance_id": launch.instance_id, "profile_scope": "host"})
        assert socket._sibling_for("alpha") is not None
        # A chat left without a viewer waits out its grace on the event loop.
        owner = runner.session_authorities.for_home(home)
        timer = asyncio.get_running_loop().call_later(3600, lambda owner=owner: None)
        owner.orphan_closes["s"] = timer
        gone = weakref.ref(owner)
        del owner
        token = set_hermes_home_override(str(home))
        try:
            plugins.get_plugin_manager()
        finally:
            reset_hermes_home_override(token)

        await runner._unserve_profile("alpha", home)

        assert hermes_home_key(home) not in plugins._plugin_managers_by_home
        assert timer.cancelled() and not socket._siblings
        del timer
        await asyncio.sleep(0)
        gc.collect()
        assert gone() is None
    finally:
        for authority in list(getattr(runner, "session_authorities", None) or []):
            close_stores_under(store_location(authority.persistence.scope))
        for _, home in homes:
            process_ownership.release(home)


def test_a_profile_cron_stopped_ticking_gives_up_its_plugins(tmp_path):
    """#148333: another gateway's profile, ticked here while that gateway was down."""
    from cron.scheduler_ownership import register_ticked_homes
    from gateway.run_profile_reconcile import _release_retired_homes
    from hermes_cli import plugins
    home = tmp_path / "b"
    write_home(home, 1)
    register_ticked_homes([home])
    try:
        read, hooks = seen(home)
        held = sys.modules[hooks[0].__module__].HELD[0]
        assert read == expected(1)
    finally:
        register_ticked_homes([])
    _release_retired_homes([])
    assert held.closed and hermes_home_key(home) not in plugins._plugin_managers_by_home
