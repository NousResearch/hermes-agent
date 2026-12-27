"""Authorization env names of bundled platforms survive a registry entry that lacks them.

They live in each plugin's ``gateway_env.AUTHZ`` (read by core straight from the file) and reach the
registry through ``register()``. A user plugin overriding a bundled platform, safe mode or a
disabled plugin must still gate on them: core's own tables always did."""

import dataclasses

import pytest

from gateway.config import Platform
from gateway.platform_env import bundled_authz

_FIELDS = ("allowed_users_env", "allow_all_env", "allow_bots_env", "own_policy_env")


def _bundled_with_authz():
    names = set(Platform._scan_bundled_plugin_platforms()[0])
    return sorted(name for name in names if bundled_authz(name))


def test_registered_entries_carry_exactly_the_file_declaration():
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    names = _bundled_with_authz()
    assert {"telegram"} <= set(names)
    for name in names:
        entry = platform_registry.get(name)
        declared = bundled_authz(name)
        assert entry is not None, name
        assert {f: getattr(entry, f) for f in declared} == declared, name


@pytest.mark.parametrize("name", ["telegram", "discord"])
def test_override_without_fields_still_gates_on_bundled_names(name, monkeypatch):
    from gateway import pairing, run_startup
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    bare = dataclasses.replace(
        platform_registry.get(name), allowed_users_env="", allow_all_env="", allow_bots_env="",
        own_policy_env=None)
    monkeypatch.setattr(platform_registry, "get", lambda value: bare if value == name else None)

    declared = bundled_authz(name)
    assert pairing._allowlist_env_for_platform(name) == declared["allowed_users_env"]
    own = run_startup._own_policy_envs(Platform(name))
    if "own_policy_env" in declared:
        assert own == (*declared["own_policy_env"], declared["allow_all_env"])
    else:
        assert own is None


def test_a_stale_bundled_env_module_reads_as_unavailable_and_warns_once(tmp_path, monkeypatch, caplog):
    from gateway.platform_env import bundled_env_rows, bundled_sibling
    for name, body in {"staleplat": "from gateway.config import Platform\nX = Platform.STALEPLAT\n",
                       "goodchat": "AUTHZ = {'allowed_users_env': 'GOODCHAT_ALLOWED_USERS'}\n"}.items():
        folder = tmp_path / "platforms" / name
        folder.mkdir(parents=True)
        for file, text in {"__init__.py": "", "plugin.yaml": f"name: {name}\n", "gateway_env.py": body}.items():
            (folder / file).write_text(text, encoding="utf-8")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path))
    bundled_sibling.cache_clear()
    try:
        assert bundled_env_rows("staleplat") is None and bundled_authz("staleplat") == {}
        assert bundled_authz("goodchat") == {"allowed_users_env": "GOODCHAT_ALLOWED_USERS"}
        warnings = [r.getMessage() for r in caplog.records if "staleplat" in r.getMessage()]
        assert len(warnings) == 1 and "AttributeError" in warnings[0], warnings
    finally:
        bundled_sibling.cache_clear()
