"""Regression tests for NousResearch/hermes-agent#2765.

A memory provider configured via ``memory.provider`` but reporting
``is_available() == False`` (e.g. missing credentials, or a systemd/gateway
service that didn't inherit ``~/.hermes/.env``) used to be dropped silently.
``agent_init`` now emits a one-time, deduped warning instead.
"""

import json
import logging
import sys

import pytest

from agent import agent_init_memory_provider as agent_init


def test_warns_once_and_dedupes(caplog):
    agent_init._warned_unavailable_providers.clear()
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        agent_init._warn_memory_provider_unavailable("hindsight")
        agent_init._warn_memory_provider_unavailable("hindsight")

    warnings = [r for r in caplog.records if "unavailable" in r.getMessage()]
    assert len(warnings) == 1, "should warn exactly once per provider (gateway dedup)"
    assert "hindsight" in warnings[0].getMessage()


def test_distinct_providers_each_warn(caplog):
    agent_init._warned_unavailable_providers.clear()
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        agent_init._warn_memory_provider_unavailable("hindsight")
        agent_init._warn_memory_provider_unavailable("mem0")

    warnings = [r for r in caplog.records if "unavailable" in r.getMessage()]
    assert len(warnings) == 2


def test_provider_reason_is_appended(caplog):
    # A provider's unavailable_reason() (e.g. the local_embedded install hint,
    # #7718) reaches the user through this warning — the only path that runs
    # when the provider is unavailable and thus never initialized.
    agent_init._warned_unavailable_providers.clear()
    hint = "Install the embedded runtime with: uv pip install hindsight-all."
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        agent_init._warn_memory_provider_unavailable("hindsight", hint)

    warnings = [r for r in caplog.records if "unavailable" in r.getMessage()]
    assert len(warnings) == 1
    assert hint in warnings[0].getMessage()


def test_parked_provider_is_reported_and_never_reinstalled(monkeypatch):
    """A provider that plugins.disabled parks (by the user, or by an update that could not install it)
    is reported once with how to turn it back on and the update's reason; it is never re-installed."""
    from hermes_cli import memory_provider_migration
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    plugin = home / "plugins" / "parkedmem"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("from agent.memory_provider import MemoryProvider\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "memory:\n  provider: parkedmem\nplugins:\n  disabled: [parkedmem]\n  disabled_by_update:\n"
        "    parkedmem: {enabled: true, reason: requires Python <3.14}\n", encoding="utf-8")
    monkeypatch.setattr(memory_provider_migration, "recover_at_startup",
                        lambda *args, **kwargs: pytest.fail("a parked provider must not be re-installed"))
    agent_init._warned_unavailable_providers.clear()
    said: list[str] = []

    assert agent_init.resolve_memory_provider("parkedmem", say=said.append) is None
    assert agent_init.resolve_memory_provider("parkedmem", say=said.append) is None
    assert len(said) == 1
    assert "hermes -p default plugins enable parkedmem` with HERMES_HOME set to" in said[0], said[0]
    assert "requires Python <3.14" in said[0]


def test_provider_that_still_fails_after_recovery_is_reported(monkeypatch):
    """An install notice from startup recovery does not explain a provider that still cannot load:
    the user is told external memory is off."""
    from hermes_cli import memory_provider_migration
    from hermes_constants import get_hermes_home

    plugin = get_hermes_home() / "plugins" / "brokenmem"

    def recover(name, say=None):
        plugin.mkdir(parents=True)
        (plugin / "__init__.py").write_text(
            "from agent.memory_provider import MemoryProvider\nimport hermes_missing_package_for_test\n", encoding="utf-8")
        say(f"Installed memory provider '{name}'.")
        return True

    monkeypatch.setattr(memory_provider_migration, "recover_at_startup", recover)
    agent_init._warned_unavailable_providers.clear()
    said: list[str] = []

    assert agent_init.resolve_memory_provider("brokenmem", say=said.append) is None
    assert len(said) == 2 and "failed to load" in said[1]


def test_an_installed_provider_that_fails_to_import_logs_the_import_error(caplog):
    """The startup log names why an installed provider did not load (a plugin importing a module core
    removed), in one WARNING line per provider, not a bare 'no provider instance found'."""
    from hermes_constants import get_hermes_home

    plugin = get_hermes_home() / "plugins" / "importfailmem"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(
        "from agent.memory_provider import MemoryProvider\nimport hermes_removed_module_for_test\n", encoding="utf-8")
    agent_init._warned_unavailable_providers.clear()

    with caplog.at_level(logging.WARNING):
        assert agent_init.resolve_memory_provider("importfailmem") is None

    named = [r.getMessage() for r in caplog.records
             if r.levelno == logging.WARNING and "No module named 'hermes_removed_module_for_test'" in r.getMessage()]
    assert len(named) == 1 and "importfailmem" in named[0] and "\n" not in named[0]


def test_a_provider_missing_its_declared_dependencies_names_them_and_the_repair(capsys):
    """#134469: an update or repair rebuilt the environment without a provider's declared Python
    dependency. Startup and `hermes memory status` say which one and how to get it back, instead of
    "the log names the error" and "NOT installed"."""
    from hermes_cli.memory_setup import cmd_status
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    plugin = home / "plugins" / "lostdeps"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        "name: lostdeps\npip_dependencies:\n  - hermes-missing-package-for-test>=1\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from agent.memory_provider import MemoryProvider\nimport hermes_missing_package_for_test\n", encoding="utf-8")
    (home / "config.yaml").write_text("memory:\n  provider: lostdeps\n", encoding="utf-8")
    agent_init._warned_unavailable_providers.clear()
    said: list[str] = []

    assert agent_init.resolve_memory_provider("lostdeps", say=said.append) is None
    assert len(said) == 1 and "hermes-missing-package-for-test>=1" in said[0] and "`hermes pm repair`" in said[0], said

    cmd_status(None)
    status = capsys.readouterr().out
    assert "dependencies missing" in status and "`hermes pm repair`" in status and "NOT installed" not in status, status


def _lost_deps_provider(name: str, manifest_extra: str = "") -> None:
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        f"name: {name}\npip_dependencies:\n  - hermes-missing-package-for-test>=1\n{manifest_extra}", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from agent.memory_provider import MemoryProvider\nimport hermes_missing_package_for_test\n", encoding="utf-8")
    (home / "config.yaml").write_text(f"memory:\n  provider: {name}\n", encoding="utf-8")
    agent_init._warned_unavailable_providers.clear()


def test_a_provider_pm_leaves_out_for_its_hermes_requirement_is_not_sent_to_pm_repair(monkeypatch):
    """PM's build leaves a provider this Hermes does not fit out (pm.workspace.hermes_fit_error),
    so `hermes pm repair` can never install its dependencies: say why instead."""
    from hermes_cli import plugins_manifest
    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "1.0.0")  # the test env has none
    _lost_deps_provider("needsnewer", "requires_hermes: \">=999\"\n")
    said: list[str] = []

    assert agent_init.resolve_memory_provider("needsnewer", say=said.append) is None
    assert len(said) == 1 and "requires hermes >=999" in said[0] and "pm repair" not in said[0], said


def test_a_dependency_the_selected_environment_holds_asks_for_a_restart_not_a_repair():
    """The generation PM selected already carries the dependency (installed after this process
    booted): a running process never switches environments, so a restart loads it, not a rebuild."""
    from pm.environments import install_key, site_packages
    from pm.paths import repo_root
    from hermes_constants import get_hermes_home

    _lost_deps_provider("restartme")
    state = get_hermes_home() / "installs" / install_key(repo_root())
    venv = state / "environments" / "g1" / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"version = {sys.version_info[0]}.{sys.version_info[1]}.0\n", encoding="utf-8")
    dist = site_packages(venv) / "hermes_missing_package_for_test-1.0.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: hermes-missing-package-for-test\nVersion: 1.0\n", encoding="utf-8")
    (state / "facts.json").write_text(json.dumps({"packages": {"venv": {"environment": str(venv)}}}), encoding="utf-8")
    said: list[str] = []

    assert agent_init.resolve_memory_provider("restartme", say=said.append) is None
    assert len(said) == 1 and "restart Hermes" in said[0] and "pm repair" not in said[0], said

