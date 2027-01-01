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
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/paas/v4"

    coding_up.append(1)
    later = _time.time() + zai_kimi._ZAI_PROBE_FAILURE_TTL_SECONDS + 1
    monkeypatch.setattr(zai_kimi.time, "time", lambda: later)
    assert resolve_api_key_provider_credentials("zai")["base_url"] == "https://api.z.ai/api/coding/paas/v4"


GENERIC, CODING = "https://api.z.ai/api/paas/v4", "https://api.z.ai/api/coding/paas/v4"


def _saved_addresses(home):
    rows = json.loads((home / "auth.json").read_text())["credential_pool"]["zai"]
    return {row["source"].removeprefix("env:"): row.get("base_url") for row in rows}


@pytest.fixture
def slow_detection(zai_home, monkeypatch):
    """Detection that answers when told to: ``finish(answer)`` runs every pending check to its end."""
    import threading

    from hermes_cli import auth_zai_kimi
    for name in ("_zai_unpersisted_endpoints", "_zai_probe_outcomes", "_zai_probe_locks"):
        monkeypatch.setattr(auth_zai_kimi, name, {})
    gate, answer = threading.Event(), {}

    def detect(_key, timeout=8.0):
        assert gate.wait(10)
        return answer.get("found")

    def finish(url):
        answer["found"] = url and {"id": "coding-global", "base_url": url, "model": "glm-5", "label": "Global"}
        gate.set()
        for thread in threading.enumerate():
            if thread.name == "zai-endpoint-probe":
                thread.join(10)
        gate.clear()

    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", detect)
    yield zai_home[0], finish
    gate.set()


@pytest.mark.parametrize("found", [CODING, None])
def test_picker_opens_never_save_the_fallback_over_a_detected_address(slow_detection, monkeypatch, found):
    """Two keys share one ``detected_endpoint`` slot, so one of them always has a check pending or failed."""
    from agent.credential_pool import load_pool
    from hermes_cli.auth_zai_kimi import deferred_zai_probe

    home, finish = slow_detection
    keys = {"GLM_API_KEY": "id.first", "ZAI_API_KEY": "id.second"}
    for name, key in keys.items():
        monkeypatch.setenv(name, key)
    from agent.credential_persistence import fingerprint_secret_value
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"zai": [
        {"id": f"row{i}", "source": f"env:{name}", "label": name, "auth_type": "api_key", "priority": i,
         "base_url": CODING, "secret_fingerprint": fingerprint_secret_value(key)}
        for i, (name, key) in enumerate(keys.items())]}}))
    for _ in range(4):
        with deferred_zai_probe():
            pool = load_pool("zai")
        assert [entry.base_url for entry in pool.entries()] == [CODING, CODING]
        assert _saved_addresses(home) == dict.fromkeys(keys, CODING)
        finish(found)
        assert _saved_addresses(home) == dict.fromkeys(keys, CODING)
    if found is None:  # a waited-for check that failed is used for the chat, as before, and saves nothing either
        assert {entry.base_url for entry in load_pool("zai").entries()} == {GENERIC}
        assert _saved_addresses(home) == dict.fromkeys(keys, CODING)


def test_a_new_key_is_saved_without_an_address_until_one_is_detected(slow_detection, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli.auth_zai_kimi import deferred_zai_probe

    home, finish = slow_detection
    monkeypatch.setenv("GLM_API_KEY_2", "id.numbered")
    with deferred_zai_probe():
        opened = load_pool("zai")
    assert [entry.base_url for entry in opened.entries()] == [GENERIC]
    assert _saved_addresses(home) == {"GLM_API_KEY_2": None}
    finish(CODING)
    assert [entry.base_url for entry in load_pool("zai").entries()] == [CODING]
    assert _saved_addresses(home) == {"GLM_API_KEY_2": CODING}
    opened.mark_exhausted_and_rotate(status_code=429)  # a pool read before the check ended writes its row
    assert _saved_addresses(home) == {"GLM_API_KEY_2": CODING}


def test_a_replaced_key_does_not_inherit_the_old_keys_address(slow_detection, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli.auth_zai_kimi import deferred_zai_probe

    home, finish = slow_detection
    monkeypatch.setenv("GLM_API_KEY", "id.old")
    with deferred_zai_probe():
        load_pool("zai")
    finish(CODING)
    load_pool("zai")
    assert _saved_addresses(home) == {"GLM_API_KEY": CODING}
    monkeypatch.setenv("GLM_API_KEY", "id.new")
    with deferred_zai_probe():
        assert [entry.base_url for entry in load_pool("zai").entries()] == [GENERIC]
    finish(None)
    assert _saved_addresses(home) == {"GLM_API_KEY": None}
