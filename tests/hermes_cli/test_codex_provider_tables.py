"""Codex ``[model_providers.*]`` table lookup: unknown must not be treated as missing."""

from __future__ import annotations

import tomllib

from hermes_cli.codex_provider_tables import (
    codex_config_path,
    current_model_provider,
    missing_model_provider_tables,
    model_provider_ids,
    model_provider_table_snippet,
)


def test_missing_file_is_unknown_not_empty(tmp_path):
    """A file that is not there is not an empty table set — other config sources may still apply."""
    missing = tmp_path / "no-such-config.toml"
    assert model_provider_ids(missing) is None
    assert missing_model_provider_tables(["x"], missing) == []


def test_present_table_is_found(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[model_providers.opencode-go]\nwire_api = "responses"\n', encoding="utf-8")
    assert model_provider_ids(path) == {"opencode-go"}
    assert missing_model_provider_tables(["opencode-go"], path) == []


def test_absent_table_is_reported_in_input_order(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[model_providers.a]\nwire_api = "responses"\n', encoding="utf-8")
    assert missing_model_provider_tables(["b"], path) == ["b"]


def test_invalid_toml_is_unknown_not_an_error(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[[[not valid toml", encoding="utf-8")
    assert model_provider_ids(path) is None
    assert missing_model_provider_tables(["x"], path) == []


def test_codex_home_env_overrides_default_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        '[model_providers.from-home]\nwire_api = "responses"\n', encoding="utf-8"
    )
    assert codex_config_path() == tmp_path / "config.toml"
    assert model_provider_ids() == {"from-home"}


def test_snippet_is_copyable_responses_table_without_secrets():
    text = model_provider_table_snippet("opencode-go")
    assert "[model_providers.opencode-go]" in text
    assert 'wire_api = "responses"' in text
    assert "api_key =" not in text


def test_snippet_quotes_a_provider_id_that_needs_it():
    text = model_provider_table_snippet("my.gw")
    assert '[model_providers."my.gw"]' in text
    assert list(tomllib.loads(text)["model_providers"]) == ["my.gw"]


def test_current_model_provider_reads_top_level_value(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('model_provider = "opencode-go"\n', encoding="utf-8")
    assert current_model_provider(path) == "opencode-go"


def test_current_model_provider_unset_or_unknown_is_none(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[model_providers.opencode-go]\n', encoding="utf-8")
    assert current_model_provider(path) is None
    assert current_model_provider(tmp_path / "absent.toml") is None
    broken = tmp_path / "broken.toml"
    broken.write_text("[[[nope", encoding="utf-8")
    assert current_model_provider(broken) is None

