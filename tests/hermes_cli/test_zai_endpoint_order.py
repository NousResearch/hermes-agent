"""Z.AI endpoint detection sends a GLM Coding Plan key to the Coding Plan endpoint (#42536)."""

from __future__ import annotations

import hashlib
import json

import pytest


class _Resp:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


@pytest.fixture
def zai_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY", "GLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    import hermes_cli.auth_zai_kimi as zai_kimi
    for state in ("_zai_jobs", "_zai_next_job_at", "_zai_unsaved", "_zai_first_wait_until"):
        monkeypatch.setattr(zai_kimi, state, {})
    # A key with Coding Plan quota and wallet balance: every endpoint answers 200.
    probed = []
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **_kw: probed.append(url) or _Resp(200))
    return home, probed


def _settle():
    """Wait for the background detections (a test may; a request never does)."""
    import hermes_cli.auth_zai_kimi as zai_kimi
    for job in list(zai_kimi._zai_jobs.values()):
        job.join(10)


def test_coding_plan_endpoint_wins_when_every_endpoint_accepts_the_key(zai_home, monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "id.planandwallet")
    from hermes_cli.auth import resolve_api_key_provider_credentials

    resolve_api_key_provider_credentials("zai")
    _settle()
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/coding/paas/v4"


def test_higher_priority_probe_wins_when_it_answers_last(zai_home, monkeypatch):
    """Completion order never decides: the Coding Plan endpoint answering last still wins."""
    import threading
    import hermes_cli.auth_zai_kimi as zai_kimi
    from hermes_cli.auth import detect_zai_endpoint
    others_answered, answered = threading.Event(), []

    def post(url, **_kw):
        if "api.z.ai/api/coding/" in url:
            assert others_answered.wait(timeout=10)
        else:
            answered.append(url)
            if len(answered) == len(zai_kimi.ZAI_ENDPOINTS) - 1:
                others_answered.set()
        return _Resp(200)

    monkeypatch.setattr(zai_kimi.httpx, "post", post)
    assert detect_zai_endpoint("id.planandwallet", timeout=1.0)["id"] == "coding-global"


@pytest.mark.parametrize(("cached_id", "cached_url", "status", "expected"), [
    ("global", "https://api.z.ai/api/paas/v4", 200, "https://api.z.ai/api/coding/paas/v4"),
    # A China-only key whose refresh fails keeps its cached URL, not the Global registry default.
    ("cn", "https://open.bigmodel.cn/api/paas/v4", 401, "https://open.bigmodel.cn/api/paas/v4"),
    ("coding-global", "https://api.z.ai/api/coding/paas/v4", 200, "https://api.z.ai/api/coding/paas/v4"),
])
def test_generic_pick_cached_by_the_old_order_is_probed_again(zai_home, monkeypatch, cached_id, cached_url, status, expected):
    """A generic pick cached by an older version is rechecked once in the background (only the
    endpoints ranked above it); the request keeps the cached pick meanwhile, and a recheck that
    finds nothing better keeps it (a China-only key stays off the Global registry default)."""
    home, _probed = zai_home
    from hermes_cli import auth
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **_kw: _Resp(status))
    detections = []
    run = zai_kimi._run_zai_detection
    monkeypatch.setattr(zai_kimi, "_run_zai_detection", lambda *a: detections.append(a[2]) or run(*a))
    key = "id.planandwallet"
    cached = {"base_url": cached_url, "endpoint_id": cached_id, "key_hash": hashlib.sha256(key.encode()).hexdigest()[:16]}
    store = {"version": 1, "providers": {"zai": {"detected_endpoint": cached}}}
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    monkeypatch.setenv("GLM_API_KEY", key)

    assert auth.resolve_api_key_provider_credentials("zai")["base_url"] == cached_url  # it does not wait
    _settle()
    assert auth.resolve_api_key_provider_credentials("zai")["base_url"] == expected
    # A new process (empty in-memory backoff) does not repeat the recheck within its window.
    monkeypatch.setattr(zai_kimi, "_zai_next_job_at", {})
    assert auth.resolve_api_key_provider_credentials("zai")["base_url"] == expected
    _settle()
    assert len(detections) == (0 if cached_id.startswith("coding-") else 1)


# An ordinary throttle whose request id happens to contain Z.AI's 1113 billing code is still a throttle.
_THROTTLE_1113_IN_REQUEST_ID = {"error": {"code": "1302", "message": "Rate limit reached"}, "request_id": "2026120111134200"}


@pytest.mark.parametrize(("outage_status", "outage_body"), [(503, None), (429, _THROTTLE_1113_IN_REQUEST_ID)])
def test_generic_pick_after_a_coding_plan_outage_is_probed_again(zai_home, monkeypatch, outage_status, outage_body):
    """A throttled/down Coding Plan probe is no verdict: the wallet-billed winner is not kept for good."""
    import time as _time
    import hermes_cli.auth_zai_kimi as zai_kimi
    from hermes_cli.auth import resolve_api_key_provider_credentials

    coding_up = []
    monkeypatch.setattr(zai_kimi.httpx, "post",
                        lambda url, **_kw: _Resp(200) if coding_up or "/coding/" not in url else _Resp(outage_status, outage_body))
    monkeypatch.setenv("GLM_API_KEY", "id.planandwallet")
    resolve_api_key_provider_credentials("zai")
    _settle()
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/paas/v4"

    coding_up.append(1)
    later = _time.time() + zai_kimi._ZAI_RECHECK_MIN_SECONDS + 1
    monkeypatch.setattr(zai_kimi.time, "time", lambda: later)
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/paas/v4"
    _settle()
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/coding/paas/v4"
