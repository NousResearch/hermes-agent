"""A ``model.base_url`` left over from another provider never carries the Codex credential there.

The installer's example config ships ``model.base_url: https://openrouter.ai/api/v1``; switching
``model.provider`` to ``openai-codex`` without clearing it must keep the Codex bearer on its own
endpoint on every route that reads ``model.base_url`` (chat pool row, singleton OAuth credential,
auxiliary client), while an arbitrary proxy or a local relay stays the override.
"""

import json
import os
from pathlib import Path

import pytest

CHATGPT = "https://chatgpt.com/backend-api/codex"
KEY = "sentinel-codex-key"
LEFTOVER = ["https://openrouter.ai/api/v1", "https://api.deepseek.com/v1", "https://inference-api.nousresearch.com/v1"]
PROXIES = ["https://codex-proxy.example.test/backend-api/codex", "http://127.0.0.1:8400/backend-api/codex"]


def _home(monkeypatch, base_url: str) -> Path:
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    import hermes_yaml as yaml
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"model": {"provider": "openai-codex", "default": "gpt-5.5", "base_url": base_url}}))
    return home


def _write_pool(home: Path) -> None:
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
        "credential_pool": {"openai-codex": [{
            "id": "row", "label": "row", "auth_type": "api_key", "priority": 0,
            "source": "manual", "access_token": KEY, "base_url": CHATGPT,
        }]},
    }))


def _write_singleton(home: Path) -> None:
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {
            "tokens": {"access_token": KEY, "refresh_token": "sentinel-refresh"},
            "last_refresh": "2026-09-24T00:00:00Z", "auth_mode": "chatgpt"}},
    }))


def _routes(monkeypatch, base_url: str) -> dict:
    """The endpoint each Codex route pairs the credential with for this ``model.base_url``."""
    from agent import auxiliary_client as aux
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = _home(monkeypatch, base_url)
    _write_pool(home)
    chat = resolve_runtime_provider(requested="openai-codex")
    aux_key, aux_url = aux._resolve_codex_credential_and_base()
    _write_singleton(home)
    single = resolve_codex_runtime_credentials(read_only=True)
    assert KEY == chat["api_key"] == aux_key == single["api_key"]
    return {"chat_pool": chat["base_url"], "aux_pool": aux_url, "singleton": single["base_url"]}


@pytest.mark.parametrize("leftover", LEFTOVER)
def test_codex_credential_stays_off_another_providers_endpoint(monkeypatch, leftover):
    assert _routes(monkeypatch, leftover) == {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT}


@pytest.mark.parametrize("proxy", PROXIES)
def test_codex_proxy_in_model_base_url_still_routes(monkeypatch, proxy):
    assert _routes(monkeypatch, proxy) == {"chat_pool": proxy, "aux_pool": proxy, "singleton": proxy}


def test_setup_written_codex_url_routes_without_a_warning(monkeypatch, caplog):
    """``hermes model`` writes the Codex URL itself into ``model.base_url``: that is not a leftover."""
    with caplog.at_level("WARNING", logger="hermes_cli.runtime_provider"):
        assert _routes(monkeypatch, CHATGPT) == {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT}
    assert "Ignoring model.base_url" not in caplog.text
