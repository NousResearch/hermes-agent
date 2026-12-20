"""Regression: the catalog fingerprint tracks *which* credential serves a provider.

``_credential_fingerprint`` hashed the whole ``auth.json`` file (digest + mtime), and the
credential pool rewrites auth.json on every routine state change (request counts, 402 quota
marks, token renewals). Each write changed the fingerprint, so every provider's cached model
list became invalid and the /model picker fell back to the plugin's short static
``fallback_models`` list until a refresh landed.

The identity must still change when the *credential* changes: a rotated API key, a different
account, an entitlement or endpoint change, or a borrowed global-root credential rotated under
a named profile.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from hermes_cli import models


def _jwt(claims: dict) -> str:
    def _seg(obj) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    return f"{_seg({'alg': 'none', 'typ': 'JWT'})}.{_seg(claims)}.sig"


def _write_store(home, *, pool=None, providers=None):
    store = {
        "version": 1,
        "providers": providers or {},
        "active_provider": None,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "credential_pool": pool if pool is not None else {},
    }
    path = Path(home) / "auth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store), encoding="utf-8")
    return path


def _venice_row(**overrides):
    row = {
        "id": "60f719",
        "label": "VENICE_API_KEY",
        "auth_type": "api_key",
        "priority": 0,
        "source": "env:VENICE_API_KEY",
        "base_url": "https://api.venice.ai/api/v1",
        "last_status": None,
        "request_count": 0,
    }
    row.update(overrides)
    return row


def _nous_state(**overrides):
    state = {
        "access_token": _jwt({"sub": "user-1", "account_tier": "free"}),
        "refresh_token": "r",
        "scope": "inference:invoke",
        "inference_base_url": "https://inference-api.nousresearch.com/v1",
        "account_tier": "free",
    }
    state.update(overrides)
    return state


def test_pool_state_writes_do_not_change_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, pool={"venice": [_venice_row()]})
    first = models._credential_fingerprint("venice")

    _write_store(tmp_path, pool={"venice": [_venice_row(request_count=42, last_status="exhausted")]})
    assert models._credential_fingerprint("venice") == first


def test_credential_switch_changes_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, pool={"venice": [_venice_row()]})
    first = models._credential_fingerprint("venice")

    _write_store(tmp_path, pool={"venice": [_venice_row(label="VENICE_API_KEY_2")]})
    assert models._credential_fingerprint("venice") != first


def test_api_key_rotation_in_the_same_row_changes_fingerprint(tmp_path, monkeypatch):
    """Rotating the key of a manual api_key row (same id/label/source) must invalidate."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, pool={"openrouter": [_venice_row(source="manual", access_token="sk-or-one")]})
    first = models._credential_fingerprint("openrouter")

    _write_store(tmp_path, pool={"openrouter": [_venice_row(source="manual", access_token="sk-or-two")]})
    assert models._credential_fingerprint("openrouter") != first


def test_account_tier_change_changes_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, providers={"nous": _nous_state(account_tier="free")})
    first = models._credential_fingerprint("nous")

    _write_store(tmp_path, providers={"nous": _nous_state(account_tier="plus")})
    assert models._credential_fingerprint("nous") != first


def test_inference_base_url_change_changes_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, providers={"nous": _nous_state()})
    first = models._credential_fingerprint("nous")

    _write_store(tmp_path, providers={
        "nous": _nous_state(inference_base_url="https://inference.eu.nousresearch.com/v1"),
    })
    assert models._credential_fingerprint("nous") != first


def test_oauth_token_refresh_same_principal_keeps_fingerprint(tmp_path, monkeypatch):
    """A refreshed OAuth token for the SAME account must not drop the cached catalog."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, providers={"xai-oauth": {"tokens": {"access_token": _jwt({"sub": "acct-a"})}}})
    first = models._credential_fingerprint("xai-oauth")

    _write_store(tmp_path, providers={"xai-oauth": {"tokens": {"access_token": _jwt({"sub": "acct-a", "iat": 99})}}})
    assert models._credential_fingerprint("xai-oauth") == first


def test_oauth_relogin_to_another_account_changes_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_store(tmp_path, providers={"xai-oauth": {"tokens": {"access_token": _jwt({"sub": "acct-a"})}}})
    first = models._credential_fingerprint("xai-oauth")

    _write_store(tmp_path, providers={"xai-oauth": {"tokens": {"access_token": _jwt({"sub": "acct-b"})}}})
    assert models._credential_fingerprint("xai-oauth") != first


def test_borrowed_root_credential_rotation_changes_profile_fingerprint(tmp_path, monkeypatch):
    """A named profile reads the root auth store when it has no rows of its own (runtime
    fallback), so rotating that borrowed credential must invalidate the profile's fingerprint."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))

    row = {"id": "root-1", "label": "ANTHROPIC_KEY", "auth_type": "oauth", "priority": 0,
           "source": "manual", "base_url": "https://api.anthropic.com"}
    _write_store(root, pool={"anthropic": [{**row, "access_token": "sk-ant-oat-root-a"}]})
    _write_store(profile, pool={})
    first = models._credential_fingerprint("anthropic")

    _write_store(root, pool={"anthropic": [{**row, "access_token": "sk-ant-oat-root-b"}]})
    assert models._credential_fingerprint("anthropic") != first


def test_nous_agent_key_rotation_changes_fingerprint(tmp_path, monkeypatch):
    """``agent_key`` is the serving credential for Nous (``runtime_api_key`` prefers it over
    ``access_token``), so rotating it must invalidate even when ``access_token`` is unchanged."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    row = _venice_row(label="NOUS_AGENT_KEY", source="oauth", auth_type="oauth",
                      access_token="access-a", agent_key="agent-one")
    _write_store(tmp_path, pool={"nous": [row]})
    first = models._credential_fingerprint("nous")

    _write_store(tmp_path, pool={"nous": [dict(row, agent_key="agent-two")]})
    assert models._credential_fingerprint("nous") != first


def test_nous_inference_base_url_env_override_changes_fingerprint(tmp_path, monkeypatch):
    """The runtime layers ``NOUS_INFERENCE_BASE_URL`` over the persisted base URL without
    persisting it, so setting the override moves the catalog endpoint — and the fingerprint."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("NOUS_INFERENCE_BASE_URL", raising=False)
    _write_store(tmp_path, providers={"nous": _nous_state()})
    first = models._credential_fingerprint("nous")

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", "https://inference.staging.nousresearch.com/v1")
    assert models._credential_fingerprint("nous") != first
