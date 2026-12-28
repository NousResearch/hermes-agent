"""Codex app-server preflight: name the missing codex-side piece before the turn dies as -32600."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent import codex_runtime
from agent.transports import codex_app_server as app_server_mod
from agent.transports import codex_app_server_session as sess_mod


@pytest.fixture(autouse=True)
def codex_version(monkeypatch):
    """Pin the codex CLI version (default: one that validates the current provider)."""
    def use(version):
        monkeypatch.setattr(app_server_mod, "check_codex_binary", lambda *_a, **_k: (True, version))

    use("0.167.2")
    return use


def _agent(**overrides):
    warnings: list[str] = []
    base = dict(
        _codex_session=None,
        session_cwd="/tmp",
        tool_progress_callback=None,
        _cached_system_prompt="",
        ephemeral_system_prompt=None,
        provider="custom",
        requested_provider="custom:opencode-go",
        model="probe",
        _session_db=None,
        session_id=None,
        _emit_warning=warnings.append,
        base_url="https://gw.example/v1",
        key_env="OPENCODE_GO_API_KEY",
    )
    base.update(overrides)
    agent = SimpleNamespace(**base)
    agent.warnings = warnings
    return agent


def test_missing_table_warns_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("# no model_providers tables\n", encoding="utf-8")
    agent = _agent()
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    assert len(agent.warnings) == 1
    assert "opencode-go" in agent.warnings[0]
    assert "[model_providers." in agent.warnings[0]
    logged = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(logged) == 1
    assert "opencode-go" in logged[0]
    assert "[model_providers." in logged[0]


def test_missing_table_quotes_a_dotted_provider_id(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("# no model_providers tables\n", encoding="utf-8")
    agent = _agent(requested_provider="custom:my.gw")
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "my.gw")
    assert len(agent.warnings) == 1
    assert '[model_providers."my.gw"]' in agent.warnings[0]
    logged = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(logged) == 1
    assert '[model_providers."my.gw"]' in logged[0]


def test_snippet_reads_base_url_and_key_env_from_hermes_provider_entry(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("# no model_providers tables\n", encoding="utf-8")
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"providers": {"opencode-go": {"base_url": "https://hermes.example/v1", "key_env": "OPENCODE_KEY"}}},
    )
    agent = _agent(base_url="", key_env="")
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    logged = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(logged) == 1
    assert 'base_url = "https://hermes.example/v1"' in logged[0]
    assert 'env_key = "OPENCODE_KEY"' in logged[0]


@pytest.mark.parametrize("provider", ["ollama", "lmstudio"])
def test_reserved_builtin_id_warns_to_rename(tmp_path, monkeypatch, caplog, provider):
    """Codex reserves these ids: no table means codex ignores base_url, a table means it rejects
    the config — the missing-table snippet would be wrong advice, so only a rename is offered."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("# no model_providers tables\n", encoding="utf-8")
    agent = _agent(requested_provider=f"custom:{provider}")
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, provider)
        codex_runtime._warn_codex_provider_preflight(agent, provider)
    assert len(agent.warnings) == 1
    assert "Rename" in agent.warnings[0]
    assert f"{provider}-custom" in agent.warnings[0]
    assert "will fail until you add" not in agent.warnings[0]
    logged = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(logged) == 1
    assert "Rename" in logged[0]
    assert "will fail until you add" not in logged[0]


@pytest.mark.parametrize("provider", ["ollama", "lmstudio"])
def test_reserved_builtin_id_warns_even_with_table_present(tmp_path, monkeypatch, provider):
    """A table for a reserved id makes codex refuse the whole config, so it cannot be 'ok'."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        f'model_provider = "{provider}"\n[model_providers.{provider}]\nwire_api = "responses"\n',
        encoding="utf-8",
    )
    agent = _agent(requested_provider=f"custom:{provider}")
    codex_runtime._warn_codex_provider_preflight(agent, provider)
    assert len(agent.warnings) == 1
    assert "Rename" in agent.warnings[0]


def test_reserved_builtin_id_warning_does_not_need_readable_config(tmp_path, monkeypatch):
    """The rename advice holds whatever the local codex config says, so unreadable TOML still warns."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[[[definitely not toml", encoding="utf-8")
    agent = _agent(requested_provider="custom:ollama")
    codex_runtime._warn_codex_provider_preflight(agent, "ollama")
    assert len(agent.warnings) == 1
    assert "Rename" in agent.warnings[0]


def test_present_table_does_not_warn(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        'model_provider = "opencode-go"\n[model_providers.opencode-go]\nwire_api = "responses"\n',
        encoding="utf-8",
    )
    agent = _agent()
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    assert agent.warnings == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_table_without_current_provider_warns(tmp_path, monkeypatch, caplog):
    """A table alone is not enough: codex validates each turn against its config's current provider."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        '[model_providers.opencode-go]\nwire_api = "responses"\n', encoding="utf-8",
    )
    agent = _agent()
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    assert len(agent.warnings) == 1
    assert 'model_provider = "opencode-go"' in agent.warnings[0]
    logged = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(logged) == 1
    assert 'model_provider = "opencode-go"' in logged[0]
    assert "[model_providers." not in logged[0].split("model_provider =")[0], (
        "the missing-table snippet must not be offered when the table exists"
    )


def test_mismatched_current_provider_names_it(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        'model_provider = "openai"\n[model_providers.opencode-go]\nwire_api = "responses"\n',
        encoding="utf-8",
    )
    agent = _agent()
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    assert len(agent.warnings) == 1
    assert "openai" in agent.warnings[0]
    assert 'model_provider = "opencode-go"' in agent.warnings[0]


@pytest.mark.parametrize("version,warns", [("0.165.0", 0), ("0.166.0", 1), ("0.168.0", 0), ("0.178.0", 0)])
def test_current_provider_warning_follows_codex_version(tmp_path, monkeypatch, codex_version, version, warns):
    """A table alone runs fine outside 0.166-0.167, so claiming the turn will be rejected would be false."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[model_providers.opencode-go]\n", encoding="utf-8")
    codex_version(version)
    agent = _agent()
    codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    assert len(agent.warnings) == warns


def test_none_provider_does_not_read_config(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("must not read Codex config when model_provider is None")

    monkeypatch.setattr("hermes_cli.codex_provider_tables.codex_config_path", boom)
    monkeypatch.setattr("hermes_cli.codex_provider_tables.codex_provider_config", boom)
    agent = _agent()
    codex_runtime._warn_codex_provider_preflight(agent, None)
    assert agent.warnings == []


def test_unknown_config_is_silent(tmp_path, monkeypatch, caplog):
    """An unparsable config tells us nothing — advising "you are missing this" would be a guess."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[[[definitely not toml", encoding="utf-8")
    agent = _agent()
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        codex_runtime._warn_codex_provider_preflight(agent, "opencode-go")
    assert agent.warnings == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]



def test_ensure_codex_session_warns_before_starting_thread(tmp_path, monkeypatch):
    """Call site is _ensure_codex_session; the turn still proceeds (session is constructed)."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("# empty\n", encoding="utf-8")
    monkeypatch.setattr(codex_runtime, "_codex_model_provider", lambda _agent: "opencode-go")

    constructed = []

    class _Session:
        def __init__(self, **kw):
            constructed.append(kw)

        def close(self):
            pass

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", _Session)
    agent = _agent()
    codex_runtime._ensure_codex_session(agent)
    assert constructed, "preflight must not skip the codex turn"
    assert len(agent.warnings) == 1
    assert "opencode-go" in agent.warnings[0]
    assert "[model_providers." in agent.warnings[0]
