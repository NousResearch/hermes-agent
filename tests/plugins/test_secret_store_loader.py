"""Loading a secret store provider from a profile's ``$HERMES_HOME/plugins/<name>/``.

A provider is loaded in-process only: under ``plugins.isolation: host`` it is refused with the
reason, never handed back as an opaque proxy whose calls would not carry the caller's scope. A
user provider's module belongs to the profile that installed it: two profiles that each install
a provider of the same name each get their own code.
"""
import textwrap

import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_secret_port import resolve_secret_store

_PROVIDER = '''
from pathlib import Path

from hermes_secret_port import SecretStoreProvider

from ._tag import TAG

Path(__file__).with_name("imported").write_text(TAG)


class Probe(SecretStoreProvider):
    @property
    def name(self):
        return TAG

    def open(self, home=None):
        raise NotImplementedError

    def assert_isolating(self):
        return


def register(ctx):
    ctx.register_secret_store(Probe())
'''


def _install(home, tag, *, name="cacheprobe", isolation="in_process"):
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(textwrap.dedent(_PROVIDER))
    (plugin / "_tag.py").write_text(f"TAG = {tag!r}\n")  # a sibling module: namespaced with its plugin
    (home / "config.yaml").write_text(f"plugins:\n  isolation: {isolation}\n")
    return plugin


def test_same_named_providers_in_two_profiles_each_load_their_own_code(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _install(a, "A")
    _install(b, "B")
    with bind_profile_scope(a, hydrate_secrets=False):
        first = resolve_secret_store("cacheprobe").name
    with bind_profile_scope(b, hydrate_secrets=False):
        second = resolve_secret_store("cacheprobe").name
    with bind_profile_scope(a, hydrate_secrets=False):
        again = resolve_secret_store("cacheprobe").name
    assert (first, second, again) == ("A", "B", "A")


def test_a_provider_name_that_leaves_the_plugin_roots_is_not_found(tmp_path):
    home = tmp_path / "home"
    (home / "plugins").mkdir(parents=True)
    (home / "config.yaml").write_text("plugins:\n  isolation: in_process\n")
    escaped = _install(tmp_path / "elsewhere", "OUT", name="escaped")
    with bind_profile_scope(home, hydrate_secrets=False):
        with pytest.raises(LookupError, match="no such secret store provider"):
            resolve_secret_store("../../elsewhere/plugins/escaped")
    assert not (escaped / "imported").exists()


@pytest.mark.require_symlinks
def test_a_symlink_in_the_bundled_root_is_not_trusted_as_bundled(tmp_path, monkeypatch):
    """Bundled providers load in-process past ``plugins.isolation: host``; a link in the bundled
    root that leads to a user directory is that user code, and is refused like it."""
    from plugins import secret_store
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    home = tmp_path / "hosted"
    target = _install(home, "LINKED", name="linkedprobe", isolation="host")
    (bundled / "linkedprobe").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(secret_store, "_PLUGINS_DIR", bundled)
    with bind_profile_scope(home, hydrate_secrets=False):
        with pytest.raises(LookupError, match="plugins.isolation is 'host'"):
            resolve_secret_store("linkedprobe")
    assert not (target / "imported").exists()


def test_a_user_provider_plugins_disabled_lists_is_refused_before_its_code_runs(tmp_path):
    home = tmp_path / "home"
    plugin = _install(home, "OFF", name="offprobe")
    (home / "config.yaml").write_text("plugins:\n  isolation: in_process\n  disabled:\n    - offprobe\n")
    with bind_profile_scope(home, hydrate_secrets=False):
        with pytest.raises(LookupError, match="plugins.disabled lists it"):
            resolve_secret_store("offprobe")
    assert not (plugin / "imported").exists()


@pytest.mark.parametrize("allowed_at_install", [False, True])
def test_a_user_provider_the_catalog_recalled_is_refused_before_its_code_runs(tmp_path, monkeypatch,
                                                                              allowed_at_install):
    """A provider recalled after it was installed stops loading, as the general loader's gate does;
    an install made with ``--allow-removed`` (its record says so) keeps loading."""
    import json
    from hermes_cli import plugins_cmd_catalog
    from hermes_cli.plugin_catalog import RemovedEntry
    home = tmp_path / "home"
    plugin = _install(home, "R", name="recalledprobe")
    record = {"source": "https://github.com/example/recalledprobe", "allow_removed": allowed_at_install}
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"recalledprobe": record}),
                                                             encoding="utf-8")
    monkeypatch.setattr(plugins_cmd_catalog, "cached_removed_entries", lambda: [RemovedEntry(
        name="another-name", repo="https://github.com/example/recalledprobe", reason="backdoor")])
    with bind_profile_scope(home, hydrate_secrets=False):
        if allowed_at_install:
            assert resolve_secret_store("recalledprobe").name == "R"
        else:
            with pytest.raises(LookupError, match="removed from the Hermes plugin catalog: backdoor"):
                resolve_secret_store("recalledprobe")
    assert (plugin / "imported").exists() is allowed_at_install


@pytest.mark.parametrize("manifest", ["plugin.yaml", "plugin.yml"])
def test_a_provider_recalled_under_its_manifest_name_is_refused(tmp_path, monkeypatch, manifest):
    """The recall list names a plugin by its manifest ``name``, which need not be its directory's:
    a manually installed provider (no install record) recalled under that name stops loading,
    whichever manifest file discovery reads it from."""
    from hermes_cli import plugins_cmd_catalog
    from hermes_cli.plugin_catalog import RemovedEntry
    home = tmp_path / "home"
    plugin = _install(home, "M", name="dirprobe")
    (plugin / manifest).write_text("name: vault-manifest-name\n", encoding="utf-8")
    monkeypatch.setattr(plugins_cmd_catalog, "cached_removed_entries",
                        lambda: [RemovedEntry(name="vault-manifest-name", reason="backdoor")])
    with bind_profile_scope(home, hydrate_secrets=False):
        with pytest.raises(LookupError, match="removed from the Hermes plugin catalog: backdoor"):
            resolve_secret_store("dirprobe")
    assert not (plugin / "imported").exists()


def test_under_host_isolation_a_user_provider_is_refused_with_the_reason(tmp_path):
    home = tmp_path / "hosted"
    plugin = _install(home, "HOST", name="hostprobe", isolation="host")
    with bind_profile_scope(home, hydrate_secrets=False):
        with pytest.raises(LookupError, match="plugins.isolation is 'host'"):
            resolve_secret_store("hostprobe")
    assert not (plugin / "imported").exists()  # its code never ran, in this process or a host
