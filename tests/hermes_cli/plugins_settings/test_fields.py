"""``object_list`` plugin settings: stable item IDs, per-item `.env` secrets, and cleanup on removal.

Drives real manifest reading, config writer, and ``.env`` storage against a temp ``HERMES_HOME``.
"""

import pytest

from hermes_cli.config import load_config_readonly, load_env, save_env_value
from hermes_cli.plugins_manifest import validate_config_schema
from hermes_cli.plugins_settings import item_secret_env_name, plugin_settings_fields, save_plugin_settings

MANIFEST = """\
name: wp-sync
version: 1.0.0
config_schema:
  sites:
    type: object_list
    label: WordPress sites
    item_label: Site
    max_items: 2
    fields:
      url: {type: string, required: true, label: Site URL}
      retries: {type: int, default: 2}
      mode: {type: string, choices: [fast, safe], default: fast}
      password: {type: secret, label: Application password}
"""


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    pdir = home / "plugins" / "wp-sync"
    pdir.mkdir(parents=True)
    (pdir / "plugin.yaml").write_text(MANIFEST, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home, pdir


def test_object_list_assigns_stable_ids_and_preserves_secrets_on_delete(plugin_dir):
    home, pdir = plugin_dir

    save_plugin_settings("wp-sync", pdir, {
        "sites": [
            {"url": "https://one.example", "retries": 3, "mode": "safe"},
            {"url": "https://two.example", "retries": 1, "mode": "fast"},
        ],
    })
    saved = load_config_readonly()["plugins"]["entries"]["wp-sync"]["settings"]["sites"]
    assert len(saved) == 2
    id1, id2 = saved[0]["id"], saved[1]["id"]
    assert id1 != id2
    env1 = item_secret_env_name("wp-sync", "sites", id1, "password")
    env2 = item_secret_env_name("wp-sync", "sites", id2, "password")
    assert saved[0]["password_env"] == env1
    assert saved[1]["password_env"] == env2

    save_env_value(env1, "pw-one-not-real")
    save_env_value(env2, "pw-two-not-real")

    fields = {f["key"]: f for f in plugin_settings_fields("wp-sync", pdir)}
    sites = fields["sites"]
    assert sites["type"] == "object_list"
    assert sites["item_label"] == "Site"
    assert sites["max_items"] == 2
    assert sites["env_prefix"] == "WP_SYNC_SITES"
    assert sites["item_secrets"] == {
        id1: {"password": {"env": env1, "has_value": True}},
        id2: {"password": {"env": env2, "has_value": True}},
    }
    assert "not-real" not in str(sites)

    # Delete item 0; item 1 keeps its own id and secret env var, and item 0's secret is removed from .env.
    save_plugin_settings("wp-sync", pdir, {
        "sites": [{"id": id2, "url": "https://two.example", "retries": 1, "mode": "fast"}],
    })
    after = load_config_readonly()["plugins"]["entries"]["wp-sync"]["settings"]["sites"]
    assert after == [{"id": id2, "url": "https://two.example", "retries": 1, "mode": "fast", "password_env": env2}]
    env = load_env()
    assert env1 not in env
    assert env[env2] == "pw-two-not-real"
    assert "not-real" not in (home / "config.yaml").read_text(encoding="utf-8")


def test_object_list_refuses_raw_secrets_spoofed_env_duplicate_ids_and_over_limit(plugin_dir):
    _home, pdir = plugin_dir

    with pytest.raises(ValueError, match="secret"):
        save_plugin_settings("wp-sync", pdir, {"sites": [{"url": "https://a", "password": "raw"}]})
    with pytest.raises(ValueError, match="must equal"):
        save_plugin_settings("wp-sync", pdir, {"sites": [{"id": "abcd1234", "url": "https://a", "password_env": "OTHER_KEY"}]})
    with pytest.raises(ValueError, match="duplicated"):
        save_plugin_settings("wp-sync", pdir, {
            "sites": [{"id": "same1234", "url": "https://a"}, {"id": "same1234", "url": "https://b"}],
        })
    with pytest.raises(ValueError, match="at most 2"):
        save_plugin_settings("wp-sync", pdir, {
            "sites": [{"url": "https://1"}, {"url": "https://2"}, {"url": "https://3"}],
        })
    with pytest.raises(ValueError, match="number"):
        save_plugin_settings("wp-sync", pdir, {"sites": [{"url": "https://1", "retries": True}]})
    with pytest.raises(ValueError, match="choices"):
        save_plugin_settings("wp-sync", pdir, {"sites": [{"url": "https://1", "mode": "reckless"}]})


def test_validate_config_schema_warns_on_bad_object_list_items():
    schema = {
        "sites": {
            "type": "object_list",
            "max_items": 1,
            "fields": {
                "url": {"type": "string", "required": True},
                "retries": {"type": "int"},
                "password": {"type": "secret"},
            },
        },
    }
    warnings = validate_config_schema("wp-sync", schema, {
        "sites": [{"retries": True, "password": "raw"}, "not-a-dict"],
    })
    assert any("max_items is 1" in w for w in warnings)
    assert any("sites[0].url is required" in w for w in warnings)
    assert any("sites[0].retries should be int" in w for w in warnings)
    assert any("sites[0].password is a secret" in w for w in warnings)
    assert any("sites[1] should be a mapping" in w for w in warnings)
