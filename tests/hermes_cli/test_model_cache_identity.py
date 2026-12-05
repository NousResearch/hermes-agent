"""An account switch re-keys the cached /model catalog; a token refresh keeps it.

The disk row is keyed on ``_credential_fingerprint``. For an external-process provider that
fingerprint folds in the profile's ``catalog_account_identity()``, so signing in as another account
refetches through the very call ``/model`` makes, while a routine token rotation of the same account
keeps serving the row.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

import providers as _providers
from providers.base import ProviderProfile

SLUG = "fp-identity"


@pytest.fixture
def process_account(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _providers._discover_providers()
    monkeypatch.setattr(_providers, "_REGISTRY", dict(_providers._REGISTRY))
    monkeypatch.setattr(_providers, "_ALIASES", dict(_providers._ALIASES))
    monkeypatch.setattr(_providers, "_PROVIDER_LIST_CACHE", None)
    profile = ProviderProfile(
        name=SLUG, auth_type="external_process", base_url=f"process://{SLUG}",
        process_command=f"{SLUG}-cli-not-installed")

    def identity() -> str:
        try:
            claims = json.loads((tmp_path / f".{SLUG}" / "account.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "missing"
        return f"{claims.get('auth_method') or ''}|{claims.get('id_token_email') or ''}".lower()

    monkeypatch.setattr(profile, "catalog_account_identity", identity, raising=False)
    _providers.register_provider(profile)
    return tmp_path


def _write_account(home, email: str) -> None:
    path = home / f".{SLUG}" / "account.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"auth_method": "consumer", "id_token_email": email}), encoding="utf-8")


def _serve(store: dict, live_calls: list, live):
    """Drive ``/model``'s own lookup, keeping the disk cache in *store* and the live fetch in *live*."""
    import hermes_cli.models as mod

    def fetch(*_args, **_kwargs):
        live_calls.append(1)
        return live()

    with patch.object(mod, "_load_provider_models_cache", return_value=store), \
         patch.object(mod, "_store_cache_entry", side_effect=lambda key, entry: store.__setitem__(key, entry)), \
         patch.object(mod, "_spawn_swr_refresh"), \
         patch.object(mod, "provider_model_ids", side_effect=fetch):
        return mod.cached_provider_model_ids(SLUG)


def test_account_switch_refetches_and_rewrites_the_row(process_account):
    _write_account(process_account, "one@example.com")
    store: dict = {}
    live_calls: list = []

    assert _serve(store, live_calls, lambda: ["a"]) == ["a"]
    first = store[SLUG]

    _write_account(process_account, "two@example.com")
    assert _serve(store, live_calls, lambda: ["b"]) == ["b"]

    assert len(live_calls) == 2
    assert store[SLUG]["models"] == ["b"]
    assert store[SLUG]["fp"] != first["fp"]
    assert store[SLUG]["at"] > first["at"]


def test_token_rotation_serves_the_cached_row(process_account):
    _write_account(process_account, "one@example.com")
    store: dict = {}
    live_calls: list = []

    assert _serve(store, live_calls, lambda: ["a"]) == ["a"]
    first = dict(store[SLUG])

    token = process_account / f".{SLUG}" / "token"
    token.write_text('{"access_token": "rotated", "expiry": 1}', encoding="utf-8")
    assert _serve(store, live_calls, lambda: ["b"]) == ["a"]

    assert len(live_calls) == 1
    assert store[SLUG] == first
