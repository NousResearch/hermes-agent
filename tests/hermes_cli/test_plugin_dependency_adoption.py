"""A plugin whose Python dependencies PM published after this process booted loads without a restart.

A platform plugin with new dependencies (Feishu: ``lark-oapi``) is installed into a NEW dependency
generation: at gateway start (credentials present, plugin missing) or while the gateway runs (Desktop /
dashboard save, ``hermes plugins install``). Activation is a boot decision, so the gateway that did or saw
the install kept importing its boot generation: discovery logged "restart Hermes" and the adapter failed
with "lark-oapi is not installed" until somebody restarted it. PM already adopts a published generation
in place when nothing this process imported would change (``pm.environments_adopt``); discovery and the
platform dependency probe now use it. Real uv, offline wheels, temp HERMES_HOME.
"""
from __future__ import annotations

import importlib.util
import logging
import shutil

import pytest

from tests.hermes_cli.plugin_worker_support import (
    boot as boot, isolated_python as isolated_python, plugin_world as plugin_world, publish_plugins)  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def test_discovery_loads_a_plugin_whose_dependencies_were_published_after_boot(plugin_world, boot, caplog):
    from hermes_cli import plugins

    world = plugin_world
    boot(publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]}))
    publish_plugins(world, {"base": ["plugin-proof-dep==1.0"], "adds": ["plugin-proof-other"]})
    plugins._reset_plugin_managers_for_tests()
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            plugins.discover_plugins(force=True)
        loaded = plugins.get_plugin_manager()._plugins["adds"]
    finally:
        plugins._reset_plugin_managers_for_tests()

    assert loaded.error is None and (world.home / "plugins" / "adds" / "imported").is_file(), loaded.error
    assert not [r.getMessage() for r in caplog.records if "restart" in r.getMessage()]


def test_a_platform_adapter_finds_dependencies_published_after_boot(plugin_world, boot):
    """The platform was loaded (its check imports lazily) before the generation carrying its SDK
    was published: building its adapter adopts that generation instead of reporting the SDK missing."""
    from gateway.platform_registry import PlatformEntry, PlatformRegistry

    world = plugin_world
    boot(publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]}))
    registry = PlatformRegistry()
    registry.register(PlatformEntry(
        name="proofchat", label="Proof Chat", adapter_factory=lambda cfg: object(), source="plugin",
        check_fn=lambda: importlib.util.find_spec("plugin_proof_other") is not None))
    assert importlib.util.find_spec("plugin_proof_other") is None
    publish_plugins(world, {"base": ["plugin-proof-dep==1.0"], "adds": ["plugin-proof-other"]})

    assert registry.ensure_deps("proofchat") is True


def test_a_process_booted_from_the_installs_own_venv_adopts_the_first_generation(plugin_world, boot):
    """A container image runs from the venv baked into its tree until PM commits a generation (the
    first plugin install publishes one): that venv is the install's, so the process adopts the
    generation instead of asking for a container restart that would only boot into it."""
    from pm.environments import runtime_facts_path
    from pm.environments_adopt import adopt_published

    world = plugin_world
    first = publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]})
    shipped = world.core / ".venv"
    shutil.copytree(first, shipped, symlinks=True)
    runtime_facts_path(world.core).unlink()  # nothing committed yet: the image's venv is what boots
    boot(shipped)
    publish_plugins(world, {"base": ["plugin-proof-dep==1.0"], "adds": ["plugin-proof-other"]})
    assert importlib.util.find_spec("plugin_proof_other") is None

    assert adopt_published(world.core) is True
    assert importlib.util.find_spec("plugin_proof_other") is not None


def test_memory_setup_imports_a_provider_sdk_its_own_sync_published(plugin_world, boot, monkeypatch):
    """`hermes memory setup honcho` publishes a generation carrying honcho-ai, then runs the provider's
    wizard in the same process: without adopting it, the wizard found the SDK missing and crashed."""
    import pm
    from hermes_cli import memory_setup

    world = plugin_world
    boot(publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]}))
    monkeypatch.setattr(memory_setup, "memory_provider_dependency_inputs", lambda name: ({}, {"extras": []}))
    monkeypatch.setattr(pm, "sync_venv", lambda **_: publish_plugins(
        world, {"base": ["plugin-proof-dep==1.0"], "adds": ["plugin-proof-other"]}))

    assert memory_setup.prepare_memory_provider_dependencies("adds")[1] == "installed"
    assert importlib.util.find_spec("plugin_proof_other") is not None


@pytest.mark.parametrize("change_loaded_dep", [False, True])
def test_restored_memory_provider_loads_after_desktop_stops_waiting(plugin_world, boot, change_loaded_dep):
    """The gateway boots before the installer publishes. Even a cached provider may need its SDK later."""
    from plugins.memory import load_memory_provider
    from pm.environments_adopt import restart_needed

    world = plugin_world
    boot(publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]}))
    import plugin_proof_dep

    provider = world.home / "plugins" / "recall"
    provider.mkdir()
    (provider / "pyproject.toml").write_text(
        '[project]\nname="recall"\nversion="1"\ndependencies=["plugin-proof-other"]\n'
        '[tool.uv]\npackage=false\n', encoding="utf-8")
    (provider / "__init__.py").write_text(
        "class Provider:\n"
        "    def recall(self):\n"
        "        import plugin_proof_other\n"
        "        return plugin_proof_other.__version__\n"
        "def register(ctx):\n"
        "    ctx.register_memory_provider(Provider())\n", encoding="utf-8")
    # A sibling provider with a malformed declaration still loads: the dependency probe never refuses it.
    odd = world.home / "plugins" / "odd"
    odd.mkdir()
    (odd / "pyproject.toml").write_text(
        '[project]\nname="odd"\nversion="1"\noptional-dependencies=[]\n', encoding="utf-8")
    (odd / "__init__.py").write_text(
        "class Provider:\n    pass\ndef register(ctx):\n    ctx.register_memory_provider(Provider())\n",
        encoding="utf-8")
    assert load_memory_provider("odd", register_skills=False) is not None
    before = load_memory_provider("recall", register_skills=False)
    assert before is not None
    with pytest.raises(ModuleNotFoundError, match="plugin_proof_other"):
        before.recall()

    pin = "2.0" if change_loaded_dep else "1.0"
    publish_plugins(world, {"next": [f"plugin-proof-dep=={pin}"], "recall": ["plugin-proof-other"]})
    assert restart_needed(world.core)
    after = load_memory_provider("recall", register_skills=False)
    assert after is not None
    assert plugin_proof_dep.__version__ == "1.0"
    if change_loaded_dep:
        assert restart_needed(world.core)
        assert importlib.util.find_spec("plugin_proof_other") is None
    else:
        assert after.recall() == "1.0"
        assert restart_needed(world.core) is None


def test_a_second_adoption_refuses_a_change_to_what_the_boot_generation_loaded(plugin_world, boot):
    """After one adoption, modules the boot generation loaded still run from it: a later generation that
    changes one of them needs a restart, not a second in-place swap."""
    from pm.environments_adopt import adopt_published, restart_needed

    world = plugin_world
    boot(publish_plugins(world, {"base": ["plugin-proof-dep==1.0"]}))
    import plugin_proof_dep

    publish_plugins(world, {"base": ["plugin-proof-dep==1.0"], "adds": ["plugin-proof-other"]})
    assert adopt_published(world.core) is True
    publish_plugins(world, {"next": ["plugin-proof-dep==2.0"], "adds": ["plugin-proof-other"]})
    assert restart_needed(world.core)  # published, and it changes what the boot generation loaded

    assert adopt_published(world.core) is False
    assert restart_needed(world.core)
    assert plugin_proof_dep.__version__ == "1.0"
