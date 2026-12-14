"""restart_needed / adopt_selected against real generations: real uv, offline wheels, temp HERMES_HOME."""
from __future__ import annotations

from tests.hermes_cli.plugin_worker_support import (
    boot as boot, isolated_python as isolated_python, plugin_world as plugin_world, publish_plugins)  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def test_a_process_on_a_superseded_generation_needs_a_restart_until_it_adopts(plugin_world, boot):
    from pm.environments_adopt import adopt_selected, restart_needed

    world = plugin_world
    first = publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]})
    # This interpreter never booted from the install: nothing it could restart into.
    assert restart_needed(world.core) is None
    assert adopt_selected(world.core)
    boot(first)
    assert restart_needed(world.core) is None
    second = publish_plugins(world, {"base": ["plugin-proof-dep==1.0"], "adds": ["plugin-proof-other"]})
    assert second != first
    reason = restart_needed(world.core)
    assert reason and second.parent.name in reason
    assert adopt_selected(world.core)
    assert restart_needed(world.core) is None


def test_adoption_racing_a_changed_import_records_restart_pending(tmp_path, monkeypatch):
    """#169681: a changed module imported between the pre-swap check and the swap must not be
    silently adopted over — the new path stays, but a restart is recorded as needed."""
    import sys

    from hermes_cli import runtime_state
    from pm import environments_adopt as adopt_mod

    previous, selected = tmp_path / "gen1" / "venv", tmp_path / "gen2" / "venv"
    for env in (previous, selected):
        (env / "site-packages").mkdir(parents=True)
    checks = iter([[], ["plugin_proof_dep"]])  # clean before the swap, raced by the re-check
    monkeypatch.setattr(adopt_mod, "_loaded_from_changed", lambda *_: next(checks))
    monkeypatch.setattr(adopt_mod, "site_packages", lambda env: env / "site-packages")
    monkeypatch.setattr(adopt_mod, "venv_bin_dir", lambda env: env / "bin")
    monkeypatch.setattr(adopt_mod, "venv_python_version", lambda env: (3, 12))
    monkeypatch.setattr(runtime_state, "lease_generation", lambda env: None)
    monkeypatch.setattr(adopt_mod, "_adoption_mismatch", None)
    monkeypatch.setattr(adopt_mod, "_restart_pending", None)
    monkeypatch.setattr(adopt_mod, "_adopted_from", [])
    monkeypatch.setattr(sys, "path", [str(previous / "site-packages"), *sys.path])

    assert adopt_mod.adopt(previous, selected, previous) is False
    # The swap is kept (undoing it risks the mirror mismatch), but the mismatch is recorded.
    assert str(selected / "site-packages") in sys.path
    assert adopt_mod.restart_pending() and "plugin_proof_dep" in adopt_mod.restart_pending()
    assert adopt_mod.restart_needed(tmp_path) == adopt_mod.restart_pending()
    # A later adoption attempt against the now-selected generation still reports the mismatch.
    assert adopt_mod.adopt(selected, selected, selected) is False
