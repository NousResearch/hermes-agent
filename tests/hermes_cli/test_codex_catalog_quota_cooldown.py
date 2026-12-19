"""A Codex usage-limit cooldown gates inference, not model listing.

The ``/models`` endpoint still answers for an account whose weekly limit is exhausted, so the
picker must list live with the cooling-down pool row's token instead of serving a stale or
hardcoded catalog until the reset — which can be days away.
"""

import base64
import json
import time

from hermes_cli.auth import DEFAULT_CODEX_BASE_URL


def _jwt(offset_seconds: int) -> str:
    def _b64(payload: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=").decode("utf-8")

    return f"{_b64({'alg': 'none'})}.{_b64({'exp': int(time.time()) + offset_seconds})}.sig"


def _home(tmp_path, monkeypatch, entry: dict, *more: dict):
    from hermes_cli import codex_models

    home = tmp_path / "hermes"
    home.mkdir()
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"openai-codex": [entry, *more]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    seen: list = []
    monkeypatch.setattr(codex_models, "_fetch_models_from_api",
                        lambda token, **_kw: seen.append(token) or ["live-only-slug"])
    return seen


def _entry(token: str, **extra) -> dict:
    return {"id": "e0", "label": "device_code", "auth_type": "oauth", "source": "device_code",
            "priority": 0, "request_count": 0, "access_token": token, "refresh_token": "r",
            "base_url": DEFAULT_CODEX_BASE_URL, **extra}


def test_exhausted_pool_row_still_lists_live(tmp_path, monkeypatch):
    from hermes_cli.models import _codex_catalog

    token = _jwt(86400)
    seen = _home(tmp_path, monkeypatch, _entry(
        token, last_status="exhausted", last_error_code=429, last_error_reason="usage_limit_reached",
        last_error_reset_at=time.time() + 3 * 86400))

    models = _codex_catalog("openai-codex", True)

    assert seen == [token]
    assert "live-only-slug" in models


def test_expired_token_in_cooldown_does_not_list_live(tmp_path, monkeypatch):
    from hermes_cli.codex_models import codex_catalog_credential_identity
    from hermes_cli.models import _codex_catalog

    seen = _home(tmp_path, monkeypatch, _entry(
        _jwt(-60), last_status="exhausted", last_error_code=429, last_error_reason="usage_limit_reached",
        last_error_reset_at=time.time() + 3 * 86400))

    models = _codex_catalog("openai-codex", True)

    assert seen == []
    assert models and "live-only-slug" not in models
    # Expired is its own per-route cache state, not "no credentials".
    assert codex_catalog_credential_identity().startswith("expired\n")


def test_expired_first_cooling_row_falls_through_to_a_live_one(tmp_path, monkeypatch):
    from hermes_cli.codex_models import codex_catalog_credential_identity
    from hermes_cli.models import _codex_catalog

    cooling = {"last_status": "exhausted", "last_error_code": 429,
               "last_error_reason": "usage_limit_reached", "last_error_reset_at": time.time() + 3 * 86400}
    live = _jwt(86400)
    seen = _home(tmp_path, monkeypatch, _entry(_jwt(-60), **cooling),
                 {**_entry(live, **cooling), "id": "e1", "base_url": "https://gw.example/v1"})

    models = _codex_catalog("openai-codex", True)

    assert seen == [live]
    assert "live-only-slug" in models
    assert codex_catalog_credential_identity() != "missing"


def _write_auth(home, *, providers=None, pool=None) -> None:
    (home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": providers or {},
        "credential_pool": {"openai-codex": pool or []},
    }), encoding="utf-8")


def _singleton(token: str) -> dict:
    return {"openai-codex": {
        "tokens": {"access_token": token, "refresh_token": "r"}, "auth_mode": "chatgpt"}}


def _catalog_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    return home


def test_expired_singleton_catalog_falls_through_to_an_unexpired_pool_row(tmp_path, monkeypatch):
    """A singleton whose access token aged out must not hide a live pool login from discovery."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials
    from hermes_cli.codex_models import codex_catalog_credential_identity

    home = _catalog_home(tmp_path, monkeypatch)
    expired, live = _jwt(-60), _jwt(86400)
    _write_auth(home, providers=_singleton(expired), pool=[
        _entry(expired),
        {**_entry(live), "id": "e1", "base_url": "https://gw.example/v1"},
    ])

    token, route = resolve_codex_catalog_credentials()

    assert (token, route) == (live, "https://gw.example/v1")
    assert codex_catalog_credential_identity().startswith(live)


def test_expired_first_pool_row_falls_through_to_a_cooling_but_live_account(tmp_path, monkeypatch):
    """The 3/4-accounts-limited shape: the first non-cooling row's token expired, while another
    account is in quota cooldown (still listable). Discovery must use the cooling live token."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials
    from hermes_cli.codex_models import codex_catalog_credential_identity

    home = _catalog_home(tmp_path, monkeypatch)
    live = _jwt(86400)
    cooling = {"last_status": "exhausted", "last_error_code": 429,
               "last_error_reason": "usage_limit_reached",
               "last_error_reset_at": time.time() + 3 * 86400}
    _write_auth(home, pool=[
        _entry(_jwt(-60)),
        {**_entry(live, **cooling), "id": "e1", "base_url": "https://gw.example/v1"},
    ])

    token, route = resolve_codex_catalog_credentials()

    assert (token, route) == (live, "https://gw.example/v1")
    assert not codex_catalog_credential_identity().startswith("expired\n")


def test_dead_pool_row_never_supplies_catalog_credentials(tmp_path, monkeypatch):
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    dead = _jwt(86400)
    expired = _jwt(-60)
    _write_auth(home, pool=[
        {**_entry(dead), "id": "dead", "last_status": "dead", "base_url": "https://dead.example/v1"},
        {**_entry(expired), "id": "e1"},
    ])

    token, _route = resolve_codex_catalog_credentials()

    assert token == expired  # the expired state is still this principal's, never the dead row
