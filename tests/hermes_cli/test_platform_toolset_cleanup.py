"""Platform toolset cleanup: ``config unset`` list entries and the v60 migration.

Regression for #76847: ``hermes config unset platform_toolsets.cli.messaging`` used to
fail with "Config key not set", and ``hermes config migrate`` left retired toolset names
in saved lists so the startup warning persisted.
"""

import pytest
import hermes_yaml as yaml


def _write_config(home, config):
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _read_config(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").touch()
    return tmp_path


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        pytest.param(
            ["browser", "messaging", "terminal"], ["browser", "terminal"], id="list"
        ),
        pytest.param('["browser", "messaging"]', ["browser"], id="legacy-string-list"),
        pytest.param(
            ["browser", "messaging", "messaging"], ["browser"], id="duplicates"
        ),
    ],
)
def test_unset_removes_named_platform_toolset(hermes_home, saved, expected):
    from hermes_cli.config import unset_config_value

    _write_config(
        hermes_home,
        {"platform_toolsets": {"cli": saved, "telegram": ["terminal"]}},
    )

    unset_config_value("platform_toolsets.cli.messaging")

    raw = _read_config(hermes_home)
    assert raw["platform_toolsets"]["cli"] == expected
    assert raw["platform_toolsets"]["telegram"] == ["terminal"]


def test_unset_last_platform_toolset_keeps_explicit_empty_selection(hermes_home):
    from hermes_cli.config import unset_config_value

    _write_config(hermes_home, {"platform_toolsets": {"cli": ["messaging"]}})

    unset_config_value("platform_toolsets.cli.messaging")

    assert _read_config(hermes_home)["platform_toolsets"]["cli"] == []


def test_unset_unknown_platform_toolset_still_fails(hermes_home):
    from hermes_cli.config import unset_config_value

    _write_config(hermes_home, {"platform_toolsets": {"cli": ["browser"]}})

    with pytest.raises(SystemExit):
        unset_config_value("platform_toolsets.cli.messaging")

    assert _read_config(hermes_home)["platform_toolsets"]["cli"] == ["browser"]


def test_migration_drops_unknown_toolsets_and_keeps_dynamic_ones(hermes_home):
    from tests.migration_helpers import run_migrations

    _write_config(
        hermes_home,
        {
            "_config_version": 59,
            "platform_toolsets": {
                "cli": ["browser", "messaging", "terminal"],
                "telegram": '["browser", "messaging"]',
                "discord": ["mcp-github"],
                "webchat": [],
            },
            "mcp_servers": {"github": {"command": "npx"}},
        },
    )
    results = {"env_added": [], "config_added": [], "warnings": []}

    run_migrations(59, results, quiet=True)

    raw = _read_config(hermes_home)
    assert raw["platform_toolsets"]["cli"] == ["browser", "terminal"]
    assert raw["platform_toolsets"]["telegram"] == ["browser"]
    assert raw["platform_toolsets"]["discord"] == ["mcp-github"]
    assert raw["platform_toolsets"]["webchat"] == []
    assert any("messaging" in item for item in results["config_added"])


def test_migration_leaves_valid_config_untouched(hermes_home):
    from tests.migration_helpers import run_migrations

    _write_config(
        hermes_home,
        {
            "_config_version": 59,
            "platform_toolsets": {"cli": ["browser", "terminal"]},
        },
    )
    results = {"env_added": [], "config_added": [], "warnings": []}

    run_migrations(59, results, quiet=True)

    raw = _read_config(hermes_home)
    assert raw["platform_toolsets"] == {"cli": ["browser", "terminal"]}
    assert results["config_added"] == []


def test_unversioned_config_also_drops_unknown_toolset(hermes_home):
    from hermes_cli.config import migrate_config

    _write_config(
        hermes_home,
        {"platform_toolsets": {"cli": ["browser", "messaging"]}},
    )

    migrate_config(interactive=False, quiet=True)

    toolsets = _read_config(hermes_home)["platform_toolsets"]["cli"]
    assert "messaging" not in toolsets
    assert "browser" in toolsets
