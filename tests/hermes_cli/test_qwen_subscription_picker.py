"""Pins for the Qwen Plus/Pro picker catalog.

A catalog fetch must not redeem the rotating grant (force_refresh must not reach the
credential layer); the credential fingerprint stays stable so the disk cache row serves.
A 200-JSON body of unexpected shape degrades to the CLI-cached ids, never raises.
"""

import json
import threading
import time
from unittest.mock import patch

import pytest

from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID,
)


def _write_creds(tmp_path, access_token="***", expires_in_seconds=3600):
    qwen_dir = tmp_path / ".qwen"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    path = qwen_dir / "subscription_credentials.json"
    path.write_text(json.dumps({
        "revision": "rev-1",
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {"access_token": access_token, "refresh_token": "***",
                   "token_type": "Bearer", "scope": "model:invoke profile:read",
                   "expires_in": expires_in_seconds,
                   "expiresAt": int((time.time() + expires_in_seconds) * 1000)},
        "models": ["qwen4-max"],
    }), encoding="utf-8")
    return path


@pytest.fixture()
def sub_env(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return tmp_path


class _Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload) if payload is not None else ""
        self.headers = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("http error", request=None, response=None)


_CATALOG = {"data": [{"id": "qwen4-max"}, {"id": "qwen3.8-max"}]}
_TOKEN = {"access_token": "***", "refresh_token": "***",
          "token_type": "Bearer", "scope": "model:invoke profile:read", "expires_in": 3600}


def _picker_hook():
    from providers import get_provider_profile
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    hook = profile.picker_catalog
    assert hook is not None
    return hook


# ---------------------------------------------------------------------------
# Catalog fetch must not redeem the rotating grant
# ---------------------------------------------------------------------------

def test_picker_catalog_force_refresh_performs_zero_token_posts(sub_env, tmp_path):
    _write_creds(tmp_path)  # token valid for one hour
    with patch("httpx.get", return_value=_Response(payload=_CATALOG)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)) as post:
        ids = _picker_hook()(True)
    assert ids == ["qwen4-max", "qwen3.8-max"]
    assert post.call_count == 0  # a fresh token must not be re-minted on a catalog open


def test_picker_catalog_near_expiry_token_performs_zero_token_posts(sub_env, tmp_path):
    """The skew window is a redemption too: a token inside the CLI's 30 s expiry skew must not
    be re-minted by a catalog fetch. This is the passive path — ``hermes status`` enumerates
    authenticated providers through this hook and the disk cache's SWR warmer calls it with
    ``force_refresh=True`` from a daemon thread — so a refresh here rewrites the shared
    credential file and rotates the single-use grant out from under the Qwen Code CLI (#68004)."""
    from hermes_cli.auth_constants import QWEN_SUBSCRIPTION_REFRESH_SKEW_SECONDS

    path = _write_creds(tmp_path, expires_in_seconds=max(QWEN_SUBSCRIPTION_REFRESH_SKEW_SECONDS - 5, 1))
    before = path.read_bytes()
    with patch("httpx.get", return_value=_Response(payload=_CATALOG)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)) as post:
        ids = _picker_hook()(True)
    assert ids == ["qwen4-max", "qwen3.8-max"]  # the stored token still serves the probe
    assert post.call_count == 0
    assert path.read_bytes() == before  # the shared CLI file was never rewritten


@pytest.mark.parametrize("force_refresh", [False, True])
def test_picker_catalog_resolves_credentials_read_only(sub_env, tmp_path, monkeypatch, force_refresh):
    """Pin the contract itself, not one token lifetime: every catalog fetch resolves with
    ``refresh_if_expiring=False``, whichever way the caller set ``force_refresh``."""
    import hermes_cli.auth_qwen_subscription as auth_sub

    _write_creds(tmp_path)
    calls = []
    real = auth_sub.resolve_qwen_subscription_runtime_credentials

    def recording(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(auth_sub, "resolve_qwen_subscription_runtime_credentials", recording)
    with patch("httpx.get", return_value=_Response(payload=_CATALOG)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        _picker_hook()(force_refresh)
    assert calls and all(c.get("refresh_if_expiring") is False for c in calls), calls
    assert all(c.get("force_refresh") is False for c in calls), calls


def test_picker_catalog_fingerprint_stable_across_fetch(sub_env, tmp_path, monkeypatch):
    import os
    # The fingerprint reads catalog_credential_files ("~/.qwen/...") via HOME; align HOME to
    # the fixture so the pin is hermetic (never the operator's live file) and discriminating.
    monkeypatch.setenv("HOME", str(tmp_path))
    path = _write_creds(tmp_path)
    # Age the file so any refresh write bumps its mtime into a new fingerprint bucket.
    old = time.time() - 1000
    os.utime(path, (old, old))
    from hermes_cli.models import _credential_fingerprint
    fp_before = _credential_fingerprint("qwen-subscription")
    with patch("httpx.get", return_value=_Response(payload=_CATALOG)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        _picker_hook()(True)
    fp_after = _credential_fingerprint("qwen-subscription")
    assert fp_before == fp_after  # no refresh write -> disk cache row stays servable


def test_two_concurrent_picker_opens_zero_redemptions(sub_env, tmp_path):
    _write_creds(tmp_path)
    hook = _picker_hook()
    results, errors = [], []

    def open_picker():
        try:
            results.append(hook(True))
        except Exception as exc:  # surface thread failures instead of dying silently
            errors.append(exc)

    with patch("httpx.get", return_value=_Response(payload=_CATALOG)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)) as post:
        threads = [threading.Thread(target=open_picker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors
    assert len(results) == 2
    assert post.call_count == 0
    assert all(r == ["qwen4-max", "qwen3.8-max"] for r in results)


# ---------------------------------------------------------------------------
# Unexpected 200-JSON shape degrades to the CLI-cached ids, never raises
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("body", [
    {"code": "PROXY_TOKEN_EXPIRED", "retryable": False},  # dict without "data"
    [{"id": "qwen4-max"}],                                # top-level list
    None,                                                 # null body
])
def test_picker_catalog_unexpected_shape_returns_cached_ids(sub_env, tmp_path, body):
    _write_creds(tmp_path)
    with patch("httpx.get", return_value=_Response(payload=body)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        ids = _picker_hook()(False)
    assert ids == ["qwen4-max"]  # CLI-cached fallback, no exception


@pytest.mark.parametrize("body", [
    {"code": "PROXY_TOKEN_EXPIRED", "retryable": False},
    [{"id": "qwen4-max"}],
    None,
])
def test_provider_model_ids_degrades_on_unexpected_shape(sub_env, tmp_path, body):
    _write_creds(tmp_path)
    from hermes_cli.models import provider_model_ids
    with patch("httpx.get", return_value=_Response(payload=body)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        ids = provider_model_ids("qwen-subscription")
    assert isinstance(ids, list) and ids  # degrades to a usable catalog, never crashes


def test_picker_catalog_http_error_degrades_to_cached_ids(sub_env, tmp_path):
    # A 401/5xx catalog response (raise_for_status) must degrade to the CLI-cached ids, never
    # serve the error body's decoy catalog. Dropping raise_for_status would parse the decoy ids.
    _write_creds(tmp_path)
    decoy = {"data": [{"id": "decoy-model"}]}
    with patch("httpx.get", return_value=_Response(401, payload=decoy)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        ids = _picker_hook()(False)
    assert ids == ["qwen4-max"]  # CLI-cached fallback; the 401 decoy catalog is never served


def test_picker_catalog_live_ids_use_js_trim(sub_env, tmp_path):
    # Live catalog ids are normalized with the module's JS-trim set (like the cached ids),
    # not Python str.strip(): a leading U+FEFF BOM is removed (Python strip would keep it).
    _write_creds(tmp_path)
    bom_catalog = {"data": [{"id": "\ufeffqwen4-max"}]}
    with patch("httpx.get", return_value=_Response(payload=bom_catalog)), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        ids = _picker_hook()(False)
    assert ids == ["qwen4-max"]  # BOM removed by the JS set; Python str.strip() would keep it


def test_picker_catalog_invalid_url_degrades_to_cached_ids(sub_env, tmp_path):
    # A malformed base URL makes httpx.get raise httpx.InvalidURL (NOT an HTTPError subclass);
    # the degrade must cover it so the picker listing never escapes with an unhandled exception.
    import httpx
    _write_creds(tmp_path)
    with patch("httpx.get", side_effect=httpx.InvalidURL("malformed base url")), \
         patch("httpx.post", return_value=_Response(payload=_TOKEN)):
        ids = _picker_hook()(False)
    assert ids == ["qwen4-max"]  # CLI-cached fallback; InvalidURL is degraded, not raised
