"""An enabled plugin whose declared Python dependency is missing from the environment Hermes runs in
(an update, repair or Store update rebuilt it without them) must not be silently off (#134469):
agent init names the dependency and the repair once per home, like the memory provider's notice."""

from agent import agent_init_memory_provider


def _install_plugin(home, name, *, needs):
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        f"name: {name}\nversion: '1.0'\npip_dependencies:\n  - {needs}\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        f"import {needs.split('>')[0].replace('-', '_')}\n\ndef register(ctx):\n    pass\n", encoding="utf-8")


def test_agent_init_names_a_plugins_missing_dependencies_once_per_home(monkeypatch):
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home
    from run_agent import AIAgent

    home = get_hermes_home()
    _install_plugin(home, "lostdeps", needs="hermes-missing-package-for-test>=1")
    _install_plugin(home, "leftoff", needs="hermes-other-missing-package>=1")  # not enabled: never ran
    (home / "config.yaml").write_text("plugins:\n  enabled: [lostdeps]\n", encoding="utf-8")
    discover_plugins(force=True)
    agent_init_memory_provider._warned_unavailable_providers.clear()
    said: list[str] = []
    monkeypatch.setattr(AIAgent, "_emit_startup_warning", lambda self, message: said.append(message))

    # A cron run before the first chat only logs; then the gateway builds an agent per message.
    for platform in ("cron", "cli", "cli"):
        AIAgent(model="test/model", api_key="test-key", base_url="http://127.0.0.1:9/v1", quiet_mode=True,
                skip_context_files=True, skip_memory=True, platform=platform)

    assert len(said) == 1, said
    assert "lostdeps" in said[0] and "hermes-missing-package-for-test>=1" in said[0], said
    assert "`hermes pm repair`" in said[0], said
    assert "leftoff" not in said[0], said
