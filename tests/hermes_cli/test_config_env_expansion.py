"""Tests for ${ENV_VAR} substitution in config.yaml values."""

import pytest

from hermes_cli.config import _expand_env_vars, load_config
from hermes_cli.config_effective import load_user_config_effective


class TestExpandEnvVars:
    def test_default_operator_fills_unset_or_empty_and_yields_to_a_set_var(self, monkeypatch):
        """``${VAR:-x}``: the default wins when the var is unset
        OR empty (bash ``:-``), a set var wins over the default, ``${env:VAR:-x}`` shares the grammar,
        and a default carrying ``$``/``{`` is not parsed (nested shapes stay literal as before)."""
        from hermes_cli.config import _env_ref_snapshot, _preserve_env_ref_templates
        from hermes_cli.config_env_refs import expand_config_refs

        monkeypatch.delenv("ENVDEF_UNSET", raising=False)
        monkeypatch.setenv("ENVDEF_EMPTY", "")
        monkeypatch.setenv("ENVDEF_SET", "from-env")
        cfg = {
            "unset": "${ENVDEF_UNSET:-fallback}",
            "empty": "${ENVDEF_EMPTY:-fallback}",
            "set": "${env:ENVDEF_SET:-fallback}",
            "composite": "https://${ENVDEF_UNSET:-api.example.com}/v1",
            "empty_default": "[${ENVDEF_UNSET:-}]",
            "nested": "${ENVDEF_UNSET:-${ENVDEF_SET}}",
        }
        assert _expand_env_vars(cfg) == {
            "unset": "fallback", "empty": "fallback", "set": "from-env",
            "composite": "https://api.example.com/v1", "empty_default": "[]",
            "nested": "${ENVDEF_UNSET:-${ENVDEF_SET}}",
        }
        # A default takes the setting's type like a variable's value does: "false" is off, not a truthy string.
        typed = expand_config_refs({"checkpoints": {"enabled": "${ENVDEF_UNSET:-false}"}})
        assert typed["checkpoints"]["enabled"] is False
        # The cache-staleness snapshot keys on the REAL var name, so a later export of the var
        # invalidates an expansion that resolved from the default (#58514 contract).
        assert "ENVDEF_UNSET" in _env_ref_snapshot(cfg)
        # Persisting the loaded config restores the authored template, never the inlined default.
        assert _preserve_env_ref_templates("fallback", "${ENVDEF_UNSET:-fallback}") == "${ENVDEF_UNSET:-fallback}"


class TestLoadConfigExpansion:
    def test_load_config_expands_env_vars(self, tmp_path, monkeypatch):
        config_yaml = (
            "model:\n"
            "  api_key: ${GOOGLE_API_KEY}\n"
            "platforms:\n"
            "  telegram:\n"
            "    token: ${TELEGRAM_BOT_TOKEN}\n"
            "plain: no-substitution\n"
        )
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.setenv("GOOGLE_API_KEY", "gsk-test-key")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1234567:ABC-token")
        # Patch the imported function's own globals. Other tests may reload
        # hermes_cli.config, making string-target monkeypatches hit a different
        # module object than this collection-time imported load_config().
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        config = load_config()

        assert config["model"]["api_key"] == "gsk-test-key"
        assert config["platforms"]["telegram"]["token"] == "1234567:ABC-token"
        assert config["plain"] == "no-substitution"


class TestLoadConfigCacheEnvStaleness:
    """The load_config() cache must not pin expansions made against a stale
    environment (#58514): a load before load_hermes_dotenv() runs, or an env
    var rotated in-process, must not keep serving the old expansion."""

    def test_env_var_appearing_after_first_load_invalidates_cache(self, tmp_path, monkeypatch):
        config_yaml = "auxiliary:\n  vision:\n    api_key: ${LATE_DOTENV_KEY_58514}\n"
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.delenv("LATE_DOTENV_KEY_58514", raising=False)
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        # First load happens before the var exists (pre-dotenv): literal kept.
        assert load_config()["auxiliary"]["vision"]["api_key"] == "${LATE_DOTENV_KEY_58514}"

        # .env load brings the var in — same file mtime/size, env changed.
        monkeypatch.setenv("LATE_DOTENV_KEY_58514", "nvapi-real")
        assert load_config()["auxiliary"]["vision"]["api_key"] == "nvapi-real"


    def test_unchanged_env_still_serves_cache(self, tmp_path, monkeypatch):
        config_yaml = "providers:\n  mistral:\n    api_key: ${STABLE_KEY_58514}\n"
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.setenv("STABLE_KEY_58514", "key-stable")
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        load_config()
        # load_config_readonly() returns the cached object itself, so object
        # identity across calls proves the cache-hit path was taken (a rebuild
        # would produce a fresh dict).
        readonly = load_config.__globals__["load_config_readonly"]
        first = readonly()
        second = readonly()

        assert first is second
        assert first["providers"]["mistral"]["api_key"] == "key-stable"


class TestLoadCliConfigExpansion:
    """Verify that load_cli_config() also expands ${VAR} references."""

    def test_cli_config_ignores_empty_terminal_section(self, tmp_path, monkeypatch):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("terminal:\n")

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr("cli._hermes_home", tmp_path)

        from cli import load_cli_config
        config = load_cli_config()

        assert isinstance(config["terminal"], dict)
        assert config["terminal"]["env_type"] == "local"


    def test_cli_config_unresolved_kept_verbatim(self, tmp_path, monkeypatch):
        config_yaml = (
            "auxiliary:\n"
            "  vision:\n"
            "    api_key: ${UNSET_CLI_VAR_ABC}\n"
        )
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)

        monkeypatch.delenv("UNSET_CLI_VAR_ABC", raising=False)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr("cli._hermes_home", tmp_path)

        from cli import load_cli_config
        config = load_cli_config()

        assert config["auxiliary"]["vision"]["api_key"] == "${UNSET_CLI_VAR_ABC}"


class TestExpansionUnderProfileScope:
    """``${VAR}`` refs must resolve against the active profile's secret scope,
    not the shared process environment (#84079): under multiplex every
    secondary profile otherwise "had" the default profile's token and fanned
    out.  Outside multiplex the scope is an overlay and environ still applies."""

    def test_scoped_ref_never_reads_another_profiles_environ(self, monkeypatch):
        from agent import secret_scope as ss

        monkeypatch.setenv("MATRIX_ACCESS_TOKEN", "default-token")
        was_active = ss.is_multiplex_active()
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"OTHER_KEY": "x"})  # profile-b: no matrix token
        try:
            assert _expand_env_vars("${MATRIX_ACCESS_TOKEN}") == "${MATRIX_ACCESS_TOKEN}"
            assert _expand_env_vars("${env:MATRIX_ACCESS_TOKEN}") == "${env:MATRIX_ACCESS_TOKEN}"
        finally:
            ss.reset_secret_scope(token)
        token = ss.set_secret_scope({"MATRIX_ACCESS_TOKEN": "c-token"})
        try:
            assert _expand_env_vars("${MATRIX_ACCESS_TOKEN}") == "c-token"
        finally:
            ss.reset_secret_scope(token)
            ss.set_multiplex_active(was_active)
        # Unscoped (default profile / single-profile CLI): legacy environ read.
        assert _expand_env_vars("${MATRIX_ACCESS_TOKEN}") == "default-token"


@pytest.mark.parametrize("load", [load_config, load_user_config_effective])
@pytest.mark.parametrize(("section", "key", "value", "text", "expected"), [
    ("checkpoints", "enabled", "${X}", "false", False),
    ("checkpoints", "enabled", "${X}", "1", True),
    ("checkpoints", "max_snapshots", "${env:X}", "7", 7),
    ("compression", "threshold", "${X}", "0.35", 0.35),
    ("approvals", "deny", "${X}", '["*curl*"]', ["*curl*"]),
    # Text the setting's type cannot hold stays text, and never exits or raises.
    ("approvals", "deny", "${X}", "[broken", "[broken"),
    ("approvals", "deny", "${X}", "5", "5"),
    ("approvals", "deny", "${X}", "[2024-13-45]", "[2024-13-45]"),
    # "none" is an explicit "no limit"; None would read as "not set" and pick a fallback cap.
    ("agent", "max_turns", "${X}", "none", "none"),
    ("agent", "max_turns", "${X}", "12", 12),
    # A string setting, a path with no default, mixed text and an unset name are left alone.
    ("approvals", "mode", "${X}", "off", "off"),
    ("checkpoints", "no_such_setting", "${X}", "false", "false"),
    ("checkpoints", "max_snapshots", "1${X}", "7", "17"),
    ("checkpoints", "enabled", "${X_UNSET}", "false", "${X_UNSET}"),
])
def test_whole_value_ref_takes_the_settings_type(tmp_path, monkeypatch, load, section, key, value, text, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("X", text)
    monkeypatch.delenv("X_UNSET", raising=False)
    (tmp_path / "config.yaml").write_text(f'{section}:\n  {key}: "{value}"\n', encoding="utf-8")

    loaded = load()[section][key]

    assert (type(loaded), loaded) == (type(expected), expected)
