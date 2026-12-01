"""Secret store providers route to ``plugins.secret_store``'s own discovery, never the general
``PluginManager``: an undeclared user provider is detected as exclusive by its source markers
(``hermes_cli.plugins_manifest._detect_kind_from_source``), and the bundled ``plugins/secret_store/``
directory is skipped by the general sweep whatever its manifest declares (``BUNDLED_OWN_DISCOVERY``).
"""

import hermes_yaml as yaml

from hermes_cli.plugins import PluginManager


def test_user_secret_store_plugin_auto_coerced_to_exclusive(tmp_path, monkeypatch):
    """A user-installed secret store provider (no ``kind:``) belongs to ``plugins.secret_store``
    discovery; the general manager's PluginContext has no ``register_secret_store``, so importing
    it here records a load error and runs its top level a second time."""
    hermes_home = tmp_path / "hermes_test"
    plugin_dir = hermes_home / "plugins" / "vaultish"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "vaultish"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "def register(ctx):\n    ctx.register_secret_store(object())\n", encoding="utf-8")
    (hermes_home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["vaultish"]}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    mgr = PluginManager()
    mgr.discover_and_load()

    entry = mgr._plugins["vaultish"]
    assert entry.manifest.kind == "exclusive"
    assert entry.module is None and not entry.enabled
    assert "register_secret_store" not in (entry.error or "")


def test_bundled_secret_store_provider_with_an_explicit_kind_never_runs_in_the_general_sweep(
        tmp_path, monkeypatch):
    """A manifest ``kind:`` skips the source-marker heuristic, so ``plugins/secret_store/`` is left
    to its own discovery by directory, like ``cron_providers``: its code never runs here."""
    bundled = tmp_path / "bundled"
    provider = bundled / "secret_store" / "vaultish"
    provider.mkdir(parents=True)
    ran = tmp_path / "imported"
    (provider / "plugin.yaml").write_text(
        yaml.safe_dump({"name": "vaultish", "kind": "standalone"}), encoding="utf-8")
    (provider / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(ran)!r}).write_text('ran')\n"
        "def register(ctx):\n    pass\n", encoding="utf-8")
    hermes_home = tmp_path / "hermes_test"
    hermes_home.mkdir(exist_ok=True)
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["vaultish", "secret_store/vaultish"]}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    from hermes_cli import plugins as plugins_mod
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)

    PluginManager().discover_and_load()

    assert not ran.exists()
