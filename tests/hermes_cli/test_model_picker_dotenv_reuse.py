"""Model picker builds reuse one profile secret snapshot instead of re-parsing ``.env`` per lookup (#181976)."""
from __future__ import annotations

import pytest

from agent import redact
from hermes_cli import config, dotenv_parser, env_loader, profile_env, secret_snapshot
from hermes_cli.inventory import ConfigContext, build_models_payload
from hermes_cli.model_switch_providers import list_authenticated_providers
from hermes_constants import (
    get_hermes_home, hermes_home_key, reset_hermes_home_override, set_hermes_home_override,
)


def _write_templated_dotenv(home, extra: str = "") -> None:
    lines = ["BASE_HOST=example.invalid", "API_ENDPOINT=https://${BASE_HOST}/v1"]
    if extra:
        lines.append(extra)
    (home / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_list_authenticated_providers_parses_dotenv_once(_isolate_hermes_home, monkeypatch):
    home = get_hermes_home()
    _write_templated_dotenv(home, "DEMO_API_KEY=from-dotenv")

    reads, resolves, parses = [], [], []
    real_load = profile_env.load_env_file
    real_resolve = env_loader.resolve_home_dotenv_layers
    real_parse = dotenv_parser.parse_dotenv_text

    def counted_load(path, **kwargs):
        reads.append(path)
        return real_load(path, **kwargs)

    def counted_resolve(*args, **kwargs):
        resolves.append(args[0])
        return real_resolve(*args, **kwargs)

    def counted_parse(text, *args, **kwargs):
        parses.append(len(text))
        return real_parse(text, *args, **kwargs)

    monkeypatch.setattr(profile_env, "load_env_file", counted_load)
    monkeypatch.setattr(config, "load_env_file", counted_load)
    monkeypatch.setattr(env_loader, "resolve_home_dotenv_layers", counted_resolve)
    monkeypatch.setattr(dotenv_parser, "parse_dotenv_text", counted_parse)

    list_authenticated_providers(
        for_picker=True,
        probe_custom_providers=False,
        non_blocking_catalogs=True,
        renew_logins=False,
    )

    assert len(reads) <= 1
    assert len(resolves) <= 1
    assert len(parses) <= 2


def test_build_models_payload_shares_single_snapshot(_isolate_hermes_home, monkeypatch):
    home = get_hermes_home()
    _write_templated_dotenv(home, "DEMO_API_KEY=from-dotenv")

    reads, resolves = [], []
    real_load = profile_env.load_env_file
    real_resolve = env_loader.resolve_home_dotenv_layers

    def counted_load(path, **kwargs):
        reads.append(path)
        return real_load(path, **kwargs)

    def counted_resolve(*args, **kwargs):
        resolves.append(args[0])
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(profile_env, "load_env_file", counted_load)
    monkeypatch.setattr(config, "load_env_file", counted_load)
    monkeypatch.setattr(env_loader, "resolve_home_dotenv_layers", counted_resolve)

    ctx = ConfigContext(
        current_provider="",
        current_model="",
        current_base_url="",
        user_providers={},
        custom_providers=[],
    )
    payload = build_models_payload(
        ctx,
        for_picker=True,
        probe_custom_providers=False,
        non_blocking_catalogs=True,
    )

    assert "providers" in payload
    assert len(reads) <= 1
    assert len(resolves) <= 1


def test_reuse_context_isolates_profiles_and_invalidates_on_write(_isolate_hermes_home, monkeypatch):
    monkeypatch.delenv("DEMO_API_KEY", raising=False)
    home = get_hermes_home()
    other = home / "profiles" / "p2"
    other.mkdir(parents=True)
    _write_templated_dotenv(home, "DEMO_API_KEY=one")
    _write_templated_dotenv(other, "DEMO_API_KEY=other")

    reads = []
    real_load = profile_env.load_env_file

    def counted_load(path, **kwargs):
        reads.append(path)
        return real_load(path, **kwargs)

    monkeypatch.setattr(profile_env, "load_env_file", counted_load)
    monkeypatch.setattr(config, "load_env_file", counted_load)

    with secret_snapshot.reuse_profile_secret_snapshot():
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "one"
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "one"
        assert config.get_env_value_prefer_dotenv("API_ENDPOINT") == "https://example.invalid/v1"
        assert reads == [home / ".env"]

        token = set_hermes_home_override(str(other))
        try:
            assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "other"
            assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "other"
        finally:
            reset_hermes_home_override(token)
        assert reads == [home / ".env", other / ".env"]

        config.save_env_value("DEMO_API_KEY", "two")
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "two"

    (home / ".env").write_text("DEMO_API_KEY=after-exit\n", encoding="utf-8")
    assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "after-exit"


def test_reuse_context_notes_redaction_policy_and_keeps_explicit_read(_isolate_hermes_home, monkeypatch):
    home = get_hermes_home()
    (home / ".env").write_text("HERMES_REDACT_SECRETS=true\nDEMO_API_KEY=disk\n", encoding="utf-8")
    noted = []
    monkeypatch.setattr(redact, "note_env_policy", lambda key, raw: noted.append((key, raw)))

    with secret_snapshot.reuse_profile_secret_snapshot():
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "disk"
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "disk"
        assert noted == [(hermes_home_key(home), "true")]

        override = secret_snapshot.current_profile_secret_snapshot(
            read=(home / ".env", {"DEMO_API_KEY": "explicit"}),
        )
        assert override.values["DEMO_API_KEY"] == "explicit"
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "disk"
