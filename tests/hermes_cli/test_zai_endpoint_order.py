"""Z.AI endpoint detection sends a GLM Coding Plan key to the Coding Plan endpoint (#42536)."""

from __future__ import annotations

import hashlib
import json

import pytest


class _Resp:
    def __init__(self, status_code):
        self.status_code = status_code


@pytest.fixture
def zai_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY", "GLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi, "_zai_probe_failed_until", {})
    # A key with Coding Plan quota and wallet balance: every endpoint answers 200.
    probed = []
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **_kw: probed.append(url) or _Resp(200))
    return home, probed


def test_coding_plan_endpoint_wins_when_every_endpoint_accepts_the_key(zai_home, monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "id.planandwallet")
    from hermes_cli.auth import resolve_api_key_provider_credentials

    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/coding/paas/v4"


def test_finished_higher_priority_probe_wins_when_yielded_last(zai_home, monkeypatch):
    """A probe can be done before as_completed hands it back; priority, not yield order, decides."""
    import concurrent.futures as cf
    from hermes_cli.auth import detect_zai_endpoint

    def lowest_priority_first(futures):
        cf.wait(futures)
        return reversed(list(futures))

    monkeypatch.setattr(cf, "as_completed", lowest_priority_first)
    assert detect_zai_endpoint("id.planandwallet", timeout=1.0)["id"] == "coding-global"


@pytest.mark.parametrize(("cached_id", "cached_url", "status", "expected"), [
    ("global", "https://api.z.ai/api/paas/v4", 200, "https://api.z.ai/api/coding/paas/v4"),
    # A China-only key whose refresh fails keeps its cached URL, not the Global registry default.
    ("cn", "https://open.bigmodel.cn/api/paas/v4", 401, "https://open.bigmodel.cn/api/paas/v4"),
    ("coding-global", "https://api.z.ai/api/coding/paas/v4", 200, "https://api.z.ai/api/coding/paas/v4"),
])
def test_generic_pick_cached_by_the_old_order_is_probed_again(zai_home, monkeypatch, cached_id, cached_url, status, expected):
    home, _probed = zai_home
    from hermes_cli import auth
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **_kw: _Resp(status))
    # Count detections, not HTTP calls: a won detection leaves its slower probes running.
    detections = []
    detect = auth.detect_zai_endpoint
    monkeypatch.setattr(auth, "detect_zai_endpoint", lambda *a, **kw: detections.append(1) or detect(*a, **kw))
    key = "id.planandwallet"
    cached = {"base_url": cached_url, "endpoint_id": cached_id, "key_hash": hashlib.sha256(key.encode()).hexdigest()[:16]}
    store = {"version": 1, "providers": {"zai": {"detected_endpoint": cached}}}
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    monkeypatch.setenv("GLM_API_KEY", key)

    assert auth.resolve_api_key_provider_credentials("zai")["base_url"] == expected
    assert auth.resolve_api_key_provider_credentials("zai")["base_url"] == expected
    assert len(detections) == (0 if cached_id.startswith("coding-") else 1)


def test_generic_pick_after_a_coding_plan_outage_is_probed_again(zai_home, monkeypatch):
    """A throttled/down Coding Plan probe is no verdict: the wallet-billed winner is not kept for good."""
    import time as _time
    import hermes_cli.auth_zai_kimi as zai_kimi
    from hermes_cli.auth import resolve_api_key_provider_credentials

    coding_up = []
    monkeypatch.setattr(zai_kimi.httpx, "post",
                        lambda url, **_kw: _Resp(200 if coding_up or "/coding/" not in url else 503))
    monkeypatch.setenv("GLM_API_KEY", "id.planandwallet")
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/paas/v4"

    coding_up.append(1)
    later = _time.time() + zai_kimi._ZAI_PROBE_FAILURE_TTL_SECONDS + 1
    monkeypatch.setattr(zai_kimi.time, "time", lambda: later)
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/coding/paas/v4"
