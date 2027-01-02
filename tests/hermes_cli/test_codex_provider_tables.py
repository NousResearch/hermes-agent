"""Codex ``[model_providers.*]`` table lookup: unknown must not be treated as missing."""

from __future__ import annotations

import tomllib

from hermes_cli.codex_provider_tables import (
    codex_config_path,
    codex_provider_config,
    model_provider_table_snippet,
)


def test_missing_file_is_unknown_not_empty(tmp_path):
    """A file that is not there is not an empty table set — other config sources may still apply."""
    missing = tmp_path / "no-such-config.toml"
    assert codex_provider_config(missing) is None


def test_present_table_is_found(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[model_providers.opencode-go]\nwire_api = "responses"\n', encoding="utf-8")
    assert codex_provider_config(path) == {"opencode-go"}


def test_config_without_tables_is_an_empty_set(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('model_provider = "openai"\n', encoding="utf-8")
    assert codex_provider_config(path) == set()


def test_invalid_toml_is_unknown_not_an_error(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[[[not valid toml", encoding="utf-8")
    assert codex_provider_config(path) is None


def test_codex_home_env_overrides_default_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        '[model_providers.from-home]\nwire_api = "responses"\n', encoding="utf-8"
    )
    assert codex_config_path() == tmp_path / "config.toml"
    assert codex_provider_config() == {"from-home"}


def test_snippet_is_copyable_responses_table_without_secrets():
    text = model_provider_table_snippet("opencode-go")
    assert "[model_providers.opencode-go]" in text
    assert 'wire_api = "responses"' in text
    assert "api_key =" not in text


def test_snippet_quotes_a_provider_id_that_needs_it():
    text = model_provider_table_snippet("my.gw")
    assert '[model_providers."my.gw"]' in text
    assert list(tomllib.loads(text)["model_providers"]) == ["my.gw"]
